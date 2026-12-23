"""Rowen cross-lingual consistency trigger, a protocol adaptation (Appendix D.3; Tables D.1, D.2, 15 and 16).

Rowen perturbs the question, answers it in two languages and retrieves when the answers disagree. The adaptation
keeps Rowen's prompts, K = 6 semantically equivalent questions (temperature 1.0, top-p 0.95), the Chinese
translation, the English / Chinese short answers, the equivalence judgement, z_cl = mean of the six True/False
verdicts and the fixed rule "retrieve iff z_cl < 0.6". Every stage runs on the source generator; the English answers
use the no-retrieval prompt of the source branches. Final answers come from the common fixed branches instead of
Rowen's retrieval-and-repair step.

Generation runs in fixed batches of 12 questions over the test input order; batch ``b`` is seeded with
``torch.manual_seed(42 + b)`` and each stage is split into ``generate`` calls of at most 24 sequences.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from benerag.baselines import generator as qwen
from benerag.baselines.generator import Messages
from benerag.generation.prompts import job_messages

K = 6
CONSISTENCY_THRESHOLD = 0.6
BATCH_SIZE = 12
MAX_SEQUENCES = 24
PARAPHRASE_TEMPERATURE = 1.0
PARAPHRASE_TOP_P = 0.95
MAX_NEW_TOKENS = {"paraphrase": 220, "translate": 260, "answer": 64, "judge": 4}

PARAPHRASE_TEMPLATE = "For the question [{question}], provide {k} semantically equivalent questions."
TRANSLATE_TEMPLATE = "Translate the following sentences into Chinese. Only respond with the translated sentences, one per line.\n{sentences}"
JUDGE_TEMPLATE = (
    "Your task is to determine if the content and meaning of A and B are equivalent in the context of answering Q. "
    "Respond with a binary classification. If A and B are equivalent, output 'True.', otherwise output 'False.'\n"
    "Q: {q}\nA: {a1}\nB: {a2}"
)
ZH_ANSWER_SYSTEM = "用简短的短语回答问题。如果不确定，也请简短作答。"
ZH_ANSWER_USER = "问题：{question}\n简短回答："

_FALLBACK = "\x00FALLBACK\x00"
_NUMBERING = re.compile(r"^\s*(?:[-*]|\d+[.)]?|\(\d+\))\s*")
_PREAMBLE = re.compile(r"(?i)semantically equivalent|here (?:are|is)|certainly|of course|以下是|语义等价")


def parse_numbered_lines(text: str, k: int, fallback: str) -> list[str]:
    """The first k question lines of a numbered / bulleted list, padded with ``fallback``.

    Numbering and bullets are stripped; lines without a question mark and preamble sentences are dropped.
    """
    lines = []
    for line in str(text).split("\n"):
        line = _NUMBERING.sub("", line).strip()
        if not line or ("?" not in line and "？" not in line) or _PREAMBLE.search(line):
            continue
        lines.append(line)
    lines = lines[:k]
    return lines + [fallback] * (k - len(lines))


def parse_with_fallback(text: str, question: str) -> tuple[list[str], int]:
    """K parsed lines with missing ones replaced by the original question, and the number replaced."""
    parsed = parse_numbered_lines(text, K, _FALLBACK)
    return [question if line == _FALLBACK else line for line in parsed], sum(line == _FALLBACK for line in parsed)


def paraphrase_messages(question: str) -> Messages:
    """Stage 1: K semantically equivalent questions."""
    return qwen.chat_messages(None, PARAPHRASE_TEMPLATE.format(question=question, k=K))


def translate_messages(paraphrases: Sequence[str]) -> Messages:
    """Stage 2: translation of the numbered paraphrases into Chinese."""
    sentences = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(paraphrases))
    return qwen.chat_messages(None, TRANSLATE_TEMPLATE.format(sentences=sentences))


def english_answer_messages(question: str) -> Messages:
    """Stage 3a: short English answer with the no-retrieval prompt of the source branches."""
    return job_messages("llm", question)


def chinese_answer_messages(question: str) -> Messages:
    """Stage 3b: short Chinese answer with Rowen's wording."""
    return qwen.chat_messages(ZH_ANSWER_SYSTEM, ZH_ANSWER_USER.format(question=question))


def judge_messages(question: str, english: str, chinese: str) -> Messages:
    """Stage 4: semantic-equivalence judgement of an English / Chinese answer pair."""
    return qwen.chat_messages(None, JUDGE_TEMPLATE.format(q=question, a1=english, a2=chinese))


def verdict_values(verdicts: Sequence[str]) -> list[float]:
    """Judge verdicts as 0/1 (1.0 when a verdict contains 'true', case-insensitive); z_cl is their mean."""
    return [1.0 if "true" in verdict.lower() else 0.0 for verdict in verdicts]


def batch_indices(n_rows: int, shard: int, num_shards: int) -> list[int]:
    """Global batch indices of one shard (batch b holds rows 12b .. 12b + 11)."""
    n_batches = (n_rows + BATCH_SIZE - 1) // BATCH_SIZE
    return [b for b in range(n_batches) if b % num_shards == shard]


class RowenGenerator:
    """Batched chat generation on the source generator (at most 24 sequences per ``generate`` call), with prompt /
    output token counts per sequence."""

    def __init__(self, device: str):
        self.device = device
        self.tokenizer = qwen.load_tokenizer()
        self.model = qwen.load_model(device, "float16")
        self.eos_ids = qwen.eos_token_ids(self.tokenizer)

    def settings(self, do_sample: bool, max_new_tokens: int) -> dict[str, Any]:
        """Decoding settings of one stage."""
        if do_sample:
            return qwen.sampled_kwargs(
                self.tokenizer, self.eos_ids, max_new_tokens, PARAPHRASE_TEMPERATURE, PARAPHRASE_TOP_P
            )
        return qwen.greedy_kwargs(self.tokenizer, self.eos_ids, max_new_tokens)

    def batch(
        self, messages: Sequence[Messages], *, do_sample: bool, max_new_tokens: int
    ) -> tuple[list[str], list[int], list[int], list[bool]]:
        """Texts, prompt token counts, generated token counts (incl. the stop token) and cap hits."""
        parts = [
            self._call(messages[i : i + MAX_SEQUENCES], self.settings(do_sample, max_new_tokens), max_new_tokens)
            for i in range(0, len(messages), MAX_SEQUENCES)
        ]
        return (
            [text for part in parts for text in part[0]],
            [count for part in parts for count in part[1]],
            [count for part in parts for count in part[2]],
            [hit for part in parts for hit in part[3]],
        )

    def _call(
        self, messages: Sequence[Messages], kwargs: dict[str, Any], max_new_tokens: int
    ) -> tuple[list[str], list[int], list[int], list[bool]]:
        import torch

        prompts = [qwen.render_chat(self.tokenizer, m) for m in messages]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(**encoded, **kwargs)
        generated = output[:, encoded["input_ids"].shape[1] :]
        texts = [t.strip() for t in self.tokenizer.batch_decode(generated, skip_special_tokens=True)]
        n_out, capped = count_generated(generated, self.eos_ids, max_new_tokens)
        return texts, [int(x) for x in encoded["attention_mask"].sum(dim=1).tolist()], n_out, capped


def count_generated(generated: Any, eos_ids: Sequence[int], max_new_tokens: int) -> tuple[list[int], list[bool]]:
    """Generated tokens up to and including the first EOS per row, and whether a row hit the cap without EOS."""
    import torch

    is_eos = torch.zeros_like(generated, dtype=torch.bool)
    for token in eos_ids:
        is_eos |= generated == token
    has_eos = is_eos.any(dim=1)
    first = torch.where(
        has_eos, is_eos.float().argmax(dim=1) + 1, torch.full_like(has_eos, generated.shape[1], dtype=torch.long)
    )
    capped = ~has_eos & (first >= max_new_tokens)
    return [int(x) for x in first.tolist()], [bool(x) for x in capped.tolist()]


def _stage(
    generator: RowenGenerator, messages: Sequence[Messages], stage: str, do_sample: bool = False
) -> tuple[list[str], list[int], list[int], list[bool]]:
    return generator.batch(messages, do_sample=do_sample, max_new_tokens=MAX_NEW_TOKENS[stage])


def rowen_batch(generator: RowenGenerator, questions: Sequence[str]) -> list[dict[str, Any]]:
    """Run the four Rowen stages of Appendix D.3 on one batch of questions (seed torch before calling)."""
    para_raw, p_in, p_out, p_cap = _stage(generator, [paraphrase_messages(q) for q in questions], "paraphrase", True)
    paras, para_fb = zip(*(parse_with_fallback(t, q) for t, q in zip(para_raw, questions, strict=True)), strict=True)
    trans_raw, t_in, t_out, t_cap = _stage(generator, [translate_messages(p) for p in paras], "translate")
    zh_paras, zh_fb = zip(*(parse_with_fallback(t, q) for t, q in zip(trans_raw, questions, strict=True)), strict=True)
    en, e_in, e_out, e_cap = _stage(generator, [english_answer_messages(p) for ps in paras for p in ps], "answer")
    zh, z_in, z_out, z_cap = _stage(generator, [chinese_answer_messages(p) for ps in zh_paras for p in ps], "answer")
    judge = [judge_messages(q, en[i * K + j], zh[i * K + j]) for i, q in enumerate(questions) for j in range(K)]
    verdicts, j_in, j_out, _ = _stage(generator, judge, "judge")
    records = []
    for i in range(len(questions)):
        rows = slice(i * K, (i + 1) * K)
        values = verdict_values(verdicts[rows])
        records.append(
            {
                "paraphrases": list(paras[i]),
                "zh_paraphrases": list(zh_paras[i]),
                "en_answers": en[rows],
                "zh_answers": zh[rows],
                "judgements": values,
                "z_cl": float(np.mean(values)),
                "paraphrase_raw": para_raw[i],
                "translation_raw": trans_raw[i],
                "judge_raw": verdicts[rows],
                "n_para_fallback": para_fb[i],
                "n_zh_fallback": zh_fb[i],
                "tokens": {
                    "para_in": p_in[i],
                    "para_out": p_out[i],
                    "trans_in": t_in[i],
                    "trans_out": t_out[i],
                    "en_in": e_in[rows],
                    "en_out": e_out[rows],
                    "zh_in": z_in[rows],
                    "zh_out": z_out[rows],
                    "judge_in": j_in[rows],
                    "judge_out": j_out[rows],
                },
                "capped": {"para": p_cap[i], "trans": t_cap[i], "en": e_cap[rows], "zh": z_cap[rows]},
            }
        )
    return records


def measured_overhead(records: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Mean recorded Rowen input and output tokens per question (templated prompts; outputs incl. stop tokens).

    This is the Rowen overhead of Table 15, measured on all 10,000 test questions.
    """

    def total(tokens: Mapping[str, Any], side: str) -> int:
        keys = ("para", "trans", "en", "zh", "judge")
        return sum(int(np.sum(tokens[f"{k}_{side}"])) for k in keys)

    return (
        float(np.mean([total(r["tokens"], "in") for r in records])),
        float(np.mean([total(r["tokens"], "out") for r in records])),
    )
