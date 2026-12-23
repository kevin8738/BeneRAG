"""Analysis of the execution-benchmark records (Table 16, Figure 4 data; Appendix G.5, Sections 4.2 and 5 text).

F1 is computed from the answers generated during execution against the reference answers (a failed execution scores
0). Per method: F1, RR, mean latency (s), p50 / p95 latency (ms) and C_tok per query, with the number of records and
of failed executions. Paired comparisons take parallel BeneRAG minus each other method per question (F1, latency in
ms, C_tok) with a question bootstrap (B = 10,000, seed 42; the same resamples for the three quantities). Repetitions
report the range of mean latencies and whether F1, RR and C_tok are unchanged across repetitions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from benerag.stats import paired_bootstrap_ci
from benerag.text import token_f1

REFERENCE = "benerag_par"
LABELS = {
    "always_llm": "Always LLM",
    "always_rag": "Always RAG",
    "qb": "Q-B",
    "benerag_par": "BeneRAG (K=3, parallel)",
    "benerag_seq": "BeneRAG (K=3, sequential)",
    "adaptive_rag": "Adaptive-RAG",
    "skr": "SKR",
    "seakr": "SeaKR",
    "rowen": "Rowen",
    "selfrag": "Self-RAG",
}
ORDER = tuple(LABELS)
TABLE_ORDER = (
    "always_llm",
    "always_rag",
    "selfrag",
    "seakr",
    "rowen",
    "adaptive_rag",
    "skr",
    "benerag_par",
    "qb",
    "benerag_seq",
)
PAIRED_QUANTITIES = (("F1", "f1", 1.0), ("latency_ms", "latency_s", 1000.0), ("c_tok", "c_tok", 1.0))
TOKEN_COST_NOT_COMPARABLE = ("selfrag",)
REPEAT_FIELDS = ("mean_latency_s", "F1", "RR", "mean_c_tok")


def score_records(records: pd.DataFrame, golds: Mapping[str, list[str]]) -> pd.DataFrame:
    """Add the token F1 (Eq. (8)) ``f1`` of each executed answer; failed executions score 0."""
    records = records.copy()
    ok = records["error"].isna()
    records["f1"] = [
        float(token_f1(a, golds[q])) if good else 0.0
        for a, q, good in zip(records["answer"], records["qid"], ok, strict=True)
    ]
    return records


def method_summary(group: pd.DataFrame) -> dict:
    """Quality, rate, latency and token-cost summary of one method's records (the columns of Table 16)."""
    latency = group["latency_s"].to_numpy(float)
    return {
        "n": int(len(group)),
        "errors": int(group["error"].notna().sum()),
        "F1": float(group["f1"].mean()),
        "RR": float(group["did_retrieve"].mean()),
        "mean_latency_s": float(np.nanmean(latency)),
        "p50_ms": float(np.nanpercentile(latency, 50) * 1000),
        "p95_ms": float(np.nanpercentile(latency, 95) * 1000),
        "mean_c_tok": float(group["c_tok"].mean()),
    }


def summarize(records: pd.DataFrame) -> dict[str, dict]:
    """Per-method summaries of scored records."""
    return {str(method): method_summary(group) for method, group in records.groupby("method")}


def paired_difference(records: pd.DataFrame, other: str, reference: str = REFERENCE) -> dict[str, dict]:
    """Reference minus ``other`` per question (paired panel of Table 16): mean and 95% bootstrap interval of F1,
    latency (ms) and C_tok."""
    ref = records[records["method"] == reference].set_index("qid")
    alt = records[records["method"] == other].set_index("qid").reindex(ref.index)
    out = {}
    for key, col, scale in PAIRED_QUANTITIES:
        diff = (ref[col].to_numpy(float) - alt[col].to_numpy(float)) * scale
        # One quantity per call: every call restarts the seed-42 stream, so all three share the same resamples, and
        # the single-column reduction gives the Table 16 intervals bit for bit.
        result = paired_bootstrap_ci({key: diff})[key]
        out[key] = {"diff": result["mean"], "ci95": result["ci95"]}
    return out


def paired_differences(records: pd.DataFrame, methods: Sequence[str], reference: str = REFERENCE) -> dict[str, dict]:
    """Paired comparisons of the reference with every other method present (one fresh resampling stream each)."""
    return {m: paired_difference(records, m, reference) for m in ORDER if m != reference and m in methods}


def repetition_summary(repetitions: Mapping[str, Mapping[str, dict]]) -> dict[str, dict]:
    """Range of mean latencies across repetitions and whether F1, RR and C_tok are unchanged (Appendix G.5)."""
    spread = {}
    for method in ORDER:
        reps = [r[method] for r in repetitions.values() if method in r]
        if len(reps) < 2:
            continue
        means = [r["mean_latency_s"] for r in reps]
        spread[method] = {
            "n_reps": len(reps),
            "min_s": float(min(means)),
            "max_s": float(max(means)),
            **{
                f"{key}_identical_across_reps": len({round(r[key], 10) for r in reps}) == 1
                for key in ("F1", "RR", "mean_c_tok")
            },
        }
    return spread


def latency_ratios(methods: Mapping[str, dict]) -> dict[str, float]:
    """Latency ratios and reductions of parallel BeneRAG quoted in Appendix G.5 and Sections 4.2 and 5."""
    par, qb, rag = methods[REFERENCE], methods["qb"], methods["always_rag"]
    ratios = {
        "benerag_par_over_qb_latency": par["mean_latency_s"] / qb["mean_latency_s"],
        "benerag_par_over_always_rag_latency": par["mean_latency_s"] / rag["mean_latency_s"],
        "retrieval_call_reduction_vs_always_rag": 1 - par["RR"],
    }
    seq = methods.get("benerag_seq")
    if seq:
        ratios.update(
            par_vs_seq_mean_reduction=1 - par["mean_latency_s"] / seq["mean_latency_s"],
            par_vs_seq_p50_reduction=1 - par["p50_ms"] / seq["p50_ms"],
            par_vs_seq_p95_reduction=1 - par["p95_ms"] / seq["p95_ms"],
        )
    return ratios


def figure_data(methods: Mapping[str, dict]) -> pd.DataFrame:
    """One row per measured method: the data plotted in Figure 4."""
    return pd.DataFrame([{"method": m, "label": LABELS[m], **methods[m]} for m in ORDER if m in methods])


def _interval(value: dict, digits: int) -> str:
    low, high = value["ci95"]
    return f"{value['diff']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def table16_markdown(methods: Mapping[str, dict], paired: Mapping[str, dict]) -> str:
    """Table 16 (per-method panel and paired panel) as Markdown."""
    lines = [
        "| Method | F1 | RR | C_tok | Mean latency (s) | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (m for m in TABLE_ORDER if m in methods):
        v = methods[m]
        lines.append(
            f"| {LABELS[m]} | {v['F1']:.4f} | {v['RR']:.3f} | {v['mean_c_tok']:.1f} | "
            f"{v['mean_latency_s']:.3f} | {v['p50_ms']:.0f} | {v['p95_ms']:.0f} |"
        )
    lines += [
        "",
        f"Paired: {LABELS[REFERENCE]} minus reference (95% question-bootstrap intervals)",
        "",
        "| Reference | dF1 [95% CI] | dLatency ms [95% CI] | dC_tok [95% CI] |",
        "|---|---|---|---|",
    ]
    for m in (m for m in TABLE_ORDER if m in paired):
        d = paired[m]
        c_tok = "---" if m in TOKEN_COST_NOT_COMPARABLE else _interval(d["c_tok"], 1)
        lines.append(f"| {LABELS[m]} | {_interval(d['F1'], 4)} | {_interval(d['latency_ms'], 1)} | {c_tok} |")
    return "\n".join(lines)
