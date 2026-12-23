"""Self-RAG full-system reference with its own generator and decisions (Appendix D.3; Tables D.1, D.2 and 16).

Self-RAG is not attached to the fixed source generator: ``selfrag/selfrag_llama2_7b`` decides retrieval from its
reflection tokens (retrieve iff P([Retrieval]) / (P([Retrieval]) + P([No Retrieval])) > 0.2), writes its own answers
and is scored on them against the gold answers. When it retrieves, the first two of the question's top-3 context
chunks are each scored by the relevance / support / utility critics (score = isrel + issup + 0.5 isuse) and the best
candidate answer is kept. The official special tokens of the checkpoint are used.

Two prompt styles keep the official "### Instruction / ### Response" wrapper and the reflection-token structure and
change only the instruction body:
  ``aligned``       the short-answer instruction of the source branches (Tables D.1 and D.2, Figure 3)
  ``short_answer``  a shorter instruction ending in "Short answer:" (the execution benchmark, Table 16)
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from benerag.generation.prompts import NO_RETRIEVAL_SYSTEM, RAG_SYSTEM
from benerag.text import normalize_answer, parse_gold_answers

MODEL_NAME = "selfrag/selfrag_llama2_7b"
MODEL_REVISION = "190261383b0779ff66d2f95a73c7ad267d94b820"  # pinned Hub commit
RETRIEVE_THRESHOLD = 0.2
PASSAGE_CHAR_LIMIT = 1200
MAX_NEW_TOKENS = 100
RETRIEVED_CHUNKS = 3
SCORED_PASSAGES = 2
UTILITY_WEIGHTS = (-1.0, -0.5, 0.0, 0.5, 1.0)
REFLECTION_TOKENS = {
    "retrieve": "[Retrieval]",
    "no_retrieve": "[No Retrieval]",
    "relevant": "[Relevant]",
    "irrelevant": "[Irrelevant]",
    "fully": "[Fully supported]",
    "partially": "[Partially supported]",
    "no_support": "[No support / Contradictory]",
    **{f"util_{i}": f"[Utility:{i}]" for i in range(1, 6)},
}
SHORT_ANSWER_NO_RETRIEVAL = "Answer with a short phrase. If unsure, answer briefly anyway."
SHORT_ANSWER_RETRIEVAL = "Use the context. Answer briefly. If unsure, still answer."

_CLEANUP = (
    re.compile(r"\[Retrieve\]|\[No Retrieve\]|\[Retrieval\]|\[No Retrieval\]|\[Continue to Use Evidence\]"),
    re.compile(r"\[Relevant\]|\[Irrelevant\]"),
    re.compile(r"\[Fully supported\]|\[Partially supported\]|\[No support / Contradictory\]|\[No support\]"),
    re.compile(r"\[Utility:\d\]"),
    re.compile(r"<paragraph>.*?</paragraph>", flags=re.DOTALL),
)


@dataclass(frozen=True)
class PromptStyle:
    """Instruction bodies without and with a passage (``{question}`` is filled in)."""

    no_retrieval: str
    retrieval: str


PROMPT_STYLES = {
    "aligned": PromptStyle(
        f"{NO_RETRIEVAL_SYSTEM}\nQuestion: {{question}}\nAnswer:", f"{RAG_SYSTEM}\nQuestion: {{question}}\nAnswer:"
    ),
    "short_answer": PromptStyle(
        f"{SHORT_ANSWER_NO_RETRIEVAL}\nQuestion: {{question}}\nShort answer:",
        f"{SHORT_ANSWER_RETRIEVAL}\nQuestion: {{question}}\nAnswer:",
    ),
}


def prompt(style: str, question: str) -> str:
    """No-retrieval prompt."""
    instruction = PROMPT_STYLES[style].no_retrieval.format(question=question)
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def prompt_with_passage(style: str, question: str, passage: str) -> str:
    """Prompt with a retrieved passage after the retrieval token (passage cut at 1,200 characters)."""
    instruction = PROMPT_STYLES[style].retrieval.format(question=question)
    return (
        f"### Instruction:\n{instruction}\n\n### Response:\n"
        f"{REFLECTION_TOKENS['retrieve']}<paragraph>{passage[:PASSAGE_CHAR_LIMIT]}</paragraph>"
    )


def clean_generation(text: str) -> str:
    """Generated answer with reflection tokens and paragraph spans removed."""
    for pattern in _CLEANUP:
        text = pattern.sub("", text)
    return text.strip()


def split_context(context: str) -> list[str]:
    """Context chunks of a stored retrieval context (chunks are joined by blank lines)."""
    return [chunk for chunk in str(context).split("\n\n") if chunk.strip()]


class SelfRAGEngine:
    """Self-RAG reflection-token scoring and greedy generation on one device.

    The pinned checkpoint ships only ``.bin`` weights. Load them with Transformers' safety checks enabled.
    """

    def __init__(self, device: str, style: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if style not in PROMPT_STYLES:
            raise ValueError(f"unknown prompt style {style!r}")
        self.torch, self.style = torch, style
        self.device = torch.device(device)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        if tokenizer is None:
            raise RuntimeError(f"Could not load tokenizer for {MODEL_NAME}")
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
            use_safetensors=False,
            weights_only=True,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device)
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.max_length = None
        self.model.eval()
        self.token_ids = {key: self._token_ids(token) for key, token in REFLECTION_TOKENS.items()}

    def _token_ids(self, token: str) -> list[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and not isinstance(token_id, list) and token_id != self.tokenizer.unk_token_id:
            return [int(token_id)]
        ids = self.tokenizer.encode(token, add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"could not tokenize reflection token {token}")
        return [int(x) for x in ids]

    def _input_ids(self, text: str) -> Any:
        return self.tokenizer(text, return_tensors="pt").to(self.device)["input_ids"]

    def reflection_prob(self, input_ids: Any, key: str) -> float:
        """Probability of a reflection token after the prompt (geometric mean over multi-token spellings)."""
        torch = self.torch
        ids = self.token_ids[key]
        if len(ids) == 1:
            with torch.no_grad():
                logits = self.model(input_ids).logits[0, -1]
            return torch.log_softmax(logits, dim=-1)[ids[0]].exp().item()
        target = torch.tensor([ids], dtype=torch.long, device=input_ids.device)
        full = torch.cat([input_ids, target], dim=1)
        start = input_ids.shape[1]
        with torch.no_grad():
            logits = self.model(full).logits[0, start - 1 : start - 1 + len(ids)]
        logps = torch.log_softmax(logits, dim=-1).gather(1, full[0, start : start + len(ids)][:, None]).squeeze(1)
        return logps.mean().exp().item()

    def retrieve_score(self, question: str) -> float:
        """P([Retrieval]) / (P([Retrieval]) + P([No Retrieval]))."""
        input_ids = self._input_ids(prompt(self.style, question))
        p_retrieve = self.reflection_prob(input_ids, "retrieve")
        p_skip = self.reflection_prob(input_ids, "no_retrieve")
        return p_retrieve / (p_retrieve + p_skip + 1e-12)

    def relevance(self, question: str, passage: str) -> float:
        """Relevance critic: P([Relevant]) / (P([Relevant]) + P([Irrelevant]))."""
        input_ids = self._input_ids(prompt_with_passage(self.style, question, passage))
        p_rel, p_irr = self.reflection_prob(input_ids, "relevant"), self.reflection_prob(input_ids, "irrelevant")
        return p_rel / (p_rel + p_irr + 1e-12)

    def support_and_utility(self, question: str, passage: str, answer: str) -> tuple[float, float]:
        """Support critic (full + 0.5 partial) and expected utility (weights -1 .. 1) of an answer."""
        input_ids = self._input_ids(prompt_with_passage(self.style, question, passage) + answer)
        p_full, p_part, p_none = (self.reflection_prob(input_ids, k) for k in ("fully", "partially", "no_support"))
        support = (p_full + 0.5 * p_part) / (p_full + p_part + p_none + 1e-12)
        utility = [self.reflection_prob(input_ids, f"util_{i}") for i in range(1, 6)]
        total = sum(utility) + 1e-12
        return support, sum(w * p / total for w, p in zip(UTILITY_WEIGHTS, utility, strict=True))

    def generate(self, question: str, passage: str | None = None, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        """Greedy answer without or with a passage."""
        text = prompt_with_passage(self.style, question, passage) if passage else prompt(self.style, question)
        encoded = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            output = self.model.generate(
                **encoded, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id
            )
        raw = self.tokenizer.decode(output[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        if not isinstance(raw, str):
            raise RuntimeError("Expected a single Self-RAG answer")
        return clean_generation(raw)


def answer_question(engine: SelfRAGEngine, question: str, retrieve: Callable[[int], Sequence[str]]) -> dict[str, Any]:
    """Self-RAG decision and answer for one question; ``retrieve(k)`` returns the question's top-k chunks.

    On retrieval, the first two of the top-3 passages are scored and generated from (Appendix G.5).
    """
    score = engine.retrieve_score(question)
    if not score > RETRIEVE_THRESHOLD:
        return {"answer": engine.generate(question), "did_retrieve": False, "retrieve_score": score}
    candidates = []
    for passage in list(retrieve(RETRIEVED_CHUNKS))[:SCORED_PASSAGES]:
        relevance = engine.relevance(question, passage)
        answer = engine.generate(question, passage)
        support, utility = engine.support_and_utility(question, passage, answer)
        candidates.append({"answer": answer, "score": relevance + support + 0.5 * utility})
    if not candidates:
        return {"answer": engine.generate(question), "did_retrieve": True, "retrieve_score": score}
    best = max(candidates, key=lambda item: item["score"])
    return {"answer": best["answer"], "did_retrieve": True, "retrieve_score": score}


def own_answer_f1(prediction: object, gold: Sequence[object]) -> float:
    """Token F1 (Eq. (8)) of an own answer against the best alias, written as 2 * common / (|prediction| + |reference|).

    This form equals ``benerag.text.token_f1`` up to the last bit; the Self-RAG values of Figure 3 and Table D.2 use it.
    """
    pred = normalize_answer(prediction).split()
    best = []
    for ref in gold:
        ref_tokens = normalize_answer(ref).split()
        common = sum((Counter(pred) & Counter(ref_tokens)).values())
        best.append(
            1.0 if not pred and not ref_tokens else 0.0 if not common else 2.0 * common / (len(pred) + len(ref_tokens))
        )
    return max(best, default=0.0)


def own_answer_outcomes(answers: Sequence[str], gold: Sequence[object]) -> dict[str, np.ndarray]:
    """Token F1 of Self-RAG's own answers, as outcome columns that ignore the decision."""
    references = [parse_gold_answers(g) for g in gold]
    f1 = np.array([own_answer_f1(a, r) for a, r in zip(answers, references, strict=True)], dtype=float)
    return {"llm_f1": f1, "rag_f1": f1}
