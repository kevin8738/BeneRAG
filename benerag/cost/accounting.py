"""Token-based generation accounting (Appendix G.5, Table 15).

A method is charged for the generation calls it makes, in output-token-equivalent units: cost = 0.25 x input tokens +
output tokens. Component means are measured once on the canonical test questions with the generator's tokenizer and
chat template (Qwen3.5-9B, thinking disabled), and each row combines them with the method's retrieval rate RR:

  Always LLM        in = llm_in                                   out = s_1
  Always RAG        in = rag_in                                   out = rag_out
  question router   in = RR rag_in + (1 - RR) llm_in              out = RR rag_out + (1 - RR) s_1
  BeneRAG (K)       in = K llm_in + conf_in + RR rag_in           out = s_1 + ... + s_K + 8 + RR rag_out
  extra overhead    in = extra_in + RR rag_in + (1 - RR) llm_in   out = extra_out + RR rag_out + (1 - RR) s_1

s_j is the mean output length of the j-th no-retrieval sample and 8 the output bound of the confidence call. Question
routers (Adaptive-RAG, SKR) are charged one no-retrieval generation on skipped questions and no classifier cost. The
extra overhead is the method's own calls: SeaKR's k probe prompts as input and its generated probe tokens without stop
tokens as output; Rowen-CL's calls measured on all test questions, recorded stop tokens included. Output lengths are
text-only token counts; input counts include the chat template.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from benerag.cost.generator import TEMPLATE_KWARGS
from benerag.data.chunking import CONTEXT_CHARS as CONTEXT_CHARS
from benerag.generation.prompts import Messages, job_messages

INPUT_WEIGHT = 0.25
CONFIDENCE_OUTPUT_BOUND = 8
MAX_SAMPLES = 5


RATE_SOURCES = {
    "BeneRAG (K=1)": ("sample_count", "K=1"),
    "BeneRAG (K=3)": ("sample_count", "K=3"),
    "BeneRAG (K=5)": ("sample_count", "K=5"),
    "Adaptive-RAG": ("comparison", "Adaptive-RAG"),
    "SKR": ("comparison", "SKR"),
    "SeaKR": ("comparison", "SeaKR"),
    "Rowen": ("comparison", "Rowen"),
}


def retrieval_rates(comparison: Mapping, sample_count: Mapping) -> dict[str, float]:
    """Canonical test retrieval rates of the accounted methods, from the canonical comparison (baselines, Table D.1)
    and the sample-count table (BeneRAG with K = 1, 3, 5 samples, Table 13)."""
    tables = {
        "comparison": {name: row["rr"] for name, row in comparison["pooled"].items()},
        "sample_count": {name: row["RR"] for name, row in sample_count["rows"].items()},
    }
    return {method: float(tables[source][key]) for method, (source, key) in RATE_SOURCES.items()}


def rowen_overhead(record: Mapping) -> tuple[float, float]:
    """(input, output) tokens per question of Rowen-CL's calls, measured on every test question (Table 15), from the
    record of ``experiments/baselines/rowen_token_overhead.py``."""
    return float(record["rowen_in_measured_all"]), float(record["rowen_out_measured_all"])


def generation_cost(input_tokens: float, output_tokens: float, input_weight: float = INPUT_WEIGHT) -> float:
    """Output-token-equivalent cost of a call or a per-query mean: 0.25 x input + output (Appendix G.5)."""
    return input_weight * input_tokens + output_tokens


def display_tokens(value: float | None) -> int | None:
    """Table display: round half up to an integer."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(math.floor(value + 0.5))


class TokenCounter:
    """Token counts of chat-templated prompts and of generated texts."""

    def __init__(self, tokenizer, template_kwargs: Mapping | None = None):
        self.tokenizer = tokenizer
        self.template_kwargs = dict(TEMPLATE_KWARGS if template_kwargs is None else template_kwargs)

    def messages(self, messages: Messages) -> int:
        """Tokens of the rendered chat prompt, including the generation prompt."""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.template_kwargs
        )
        return self.text(text)

    def text(self, text: object) -> int:
        """Tokens of a plain string (no special tokens added)."""
        return len(self.tokenizer(str(text), add_special_tokens=False)["input_ids"])


def question_tokens(
    counter: TokenCounter, question: str, samples: Sequence[str], rag_answer: str, context: str
) -> dict[str, int]:
    """Prompt and output token counts of every canonical branch call for one question."""
    first = str(samples[0]) if samples else ""
    record = {
        "llm_in": counter.messages(job_messages("llm", question)),
        "conf_in": counter.messages(job_messages("conf", question, first)),
        "rag_in": counter.messages(job_messages("rag", question, context)),
        "rag_out": counter.text(rag_answer),
    }
    for j in range(MAX_SAMPLES):
        record[f"s{j + 1}_out"] = counter.text(samples[j] if j < len(samples) else "")
    return record


def per_question_tokens(counter: TokenCounter, rows: pd.DataFrame, contexts: Mapping[str, str]) -> pd.DataFrame:
    """Token counts of the test questions.

    ``rows`` has ``qid``, ``question``, ``samples`` (list of no-retrieval samples) and ``rag_answer``; ``contexts``
    maps qid to the retrieval context (already truncated to ``CONTEXT_CHARS``).
    """
    records = []
    for key, question, samples, answer in zip(
        rows["qid"], rows["question"], rows["samples"], rows["rag_answer"], strict=True
    ):
        qid = str(key)
        records.append(
            {
                "qid": qid,
                **question_tokens(counter, str(question), list(samples), answer, contexts.get(qid, "")),
            }
        )
    return pd.DataFrame(records)


@dataclass(frozen=True)
class ComponentMeans:
    """Mean tokens per question of each canonical branch call."""

    llm_in: float
    sample_out: tuple[float, ...]
    conf_in: float
    conf_out: float
    rag_in: float
    rag_out: float

    @classmethod
    def from_tokens(
        cls, tokens: pd.DataFrame, n_samples: int = MAX_SAMPLES, conf_out: float = CONFIDENCE_OUTPUT_BOUND
    ) -> ComponentMeans:
        """Means of a per-question token table (columns ``llm_in``, ``s1_out``.., ``conf_in``, ``rag_in``, ``rag_out``)."""
        return cls(
            llm_in=float(tokens["llm_in"].mean()),
            sample_out=tuple(float(tokens[f"s{j}_out"].mean()) for j in range(1, n_samples + 1)),
            conf_in=float(tokens["conf_in"].mean()),
            conf_out=float(conf_out),
            rag_in=float(tokens["rag_in"].mean()),
            rag_out=float(tokens["rag_out"].mean()),
        )

    def no_retrieval(self, k: int) -> tuple[float, float]:
        """Input and output tokens of K no-retrieval samples."""
        return k * self.llm_in, float(np.sum(self.sample_out[:k]))

    def as_dict(self) -> dict:
        """Plain dictionary (sample means as a list)."""
        out = asdict(self)
        out["sample_out"] = list(self.sample_out)
        return out


@dataclass(frozen=True)
class RowSpec:
    """One accounting row: display name, accounting rule and its parameters."""

    method: str
    rule: str
    k: int = 1
    overhead: str | None = None


def _always_llm(c: ComponentMeans, rr: float, spec: RowSpec, extra: tuple[float, float]) -> tuple[float, float]:
    return c.no_retrieval(1)


def _always_rag(c: ComponentMeans, rr: float, spec: RowSpec, extra: tuple[float, float]) -> tuple[float, float]:
    return c.rag_in, c.rag_out


def _question_router(c: ComponentMeans, rr: float, spec: RowSpec, extra: tuple[float, float]) -> tuple[float, float]:
    llm_in, llm_out = c.no_retrieval(1)
    return rr * c.rag_in + (1 - rr) * llm_in, rr * c.rag_out + (1 - rr) * llm_out


def _benerag(c: ComponentMeans, rr: float, spec: RowSpec, extra: tuple[float, float]) -> tuple[float, float]:
    llm_in, llm_out = c.no_retrieval(spec.k)
    return llm_in + c.conf_in + rr * c.rag_in, llm_out + c.conf_out + rr * c.rag_out


def _overhead(c: ComponentMeans, rr: float, spec: RowSpec, extra: tuple[float, float]) -> tuple[float, float]:
    extra_in, extra_out = extra
    return (extra_in + rr * c.rag_in + (1 - rr) * c.llm_in, extra_out + rr * c.rag_out + (1 - rr) * c.sample_out[0])


ROW_RULES = {
    "always_llm": _always_llm,
    "always_rag": _always_rag,
    "question_router": _question_router,
    "benerag": _benerag,
    "overhead": _overhead,
}

FIXED_RATES = {"always_llm": 0.0, "always_rag": 1.0}

TABLE15 = (
    RowSpec("Always LLM", "always_llm"),
    RowSpec("Always RAG", "always_rag"),
    RowSpec("SeaKR", "overhead", overhead="SeaKR"),
    RowSpec("Rowen", "overhead", overhead="Rowen"),
    RowSpec("Adaptive-RAG", "question_router"),
    RowSpec("SKR", "question_router"),
    RowSpec("BeneRAG (K=3)", "benerag", k=3),
    RowSpec("BeneRAG (K=1)", "benerag", k=1),
    RowSpec("BeneRAG (K=5)", "benerag", k=5),
)
NOT_ACCOUNTED = ("Self-RAG", "Q-B")


def cost_row(
    c: ComponentMeans,
    spec: RowSpec,
    rates: Mapping[str, float],
    overheads: Mapping[str, tuple[float, float]],
    input_weight: float = INPUT_WEIGHT,
) -> dict:
    """Input, output and generation cost of one row (unrounded and displayed)."""
    rr = float(FIXED_RATES.get(spec.rule, rates.get(spec.method, math.nan)))
    extra = overheads.get(spec.overhead, (math.nan, math.nan)) if spec.overhead else (0.0, 0.0)
    tokens_in, tokens_out = ROW_RULES[spec.rule](c, rr, spec, extra)
    cost = generation_cost(tokens_in, tokens_out, input_weight)
    return {
        "method": spec.method,
        "rr": rr,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "gen_cost": cost,
        "input_display": display_tokens(tokens_in),
        "output_display": display_tokens(tokens_out),
        "cost_display": display_tokens(cost),
    }


def cost_table(
    c: ComponentMeans,
    rates: Mapping[str, float],
    overheads: Mapping[str, tuple[float, float]],
    specs: Iterable[RowSpec] = TABLE15,
    input_weight: float = INPUT_WEIGHT,
) -> pd.DataFrame:
    """Table 15 rows in display order. Rows whose rate or overhead is missing get NaN values."""
    return pd.DataFrame([cost_row(c, spec, rates, overheads, input_weight) for spec in specs])


@dataclass(frozen=True)
class ProbeTokens:
    """SeaKR probe tokens per question: k x prompt, and the generated tokens without stop tokens."""

    prompt_input: float
    generated_without_stop: float
    n_questions: int


def seakr_probe_tokens(records: Iterable[Mapping]) -> ProbeTokens:
    """Probe token means from SeaKR probe records (``prompt_tokens``, ``gen_tokens`` and ``hit_max`` per sequence).

    A sequence that stopped before the new-token limit ends with one stop token, which is not counted as output
    (Table 15: probe generation is counted as output, excluding probe stop tokens).
    """
    records = list(records)
    prompt_input = float(np.mean([r["prompt_tokens"] * len(r["gen_tokens"]) for r in records]))
    without_stop = float(
        np.mean(
            [sum(g - (0 if hit else 1) for g, hit in zip(r["gen_tokens"], r["hit_max"], strict=True)) for r in records]
        )
    )
    return ProbeTokens(prompt_input, without_stop, len(records))


def markdown_table(table: pd.DataFrame) -> str:
    """Table 15 as Markdown with the displayed integers (methods without accounting shown with dashes)."""
    lines = ["| Method | Input tokens | Output tokens | Generation cost | RR |", "|---|---:|---:|---:|---:|"]
    columns = ["method", "input_display", "output_display", "cost_display", "rr"]
    for method, n_in, n_out, cost, rr in table[columns].itertuples(index=False, name=None):
        lines.append(f"| {method} | {n_in:,} | {n_out:,} | {cost:,} | {rr:.4f} |")
    lines += [f"| {method} | - | - | - | - |" for method in NOT_ACCOUNTED]
    return "\n".join(lines)
