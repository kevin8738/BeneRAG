"""Canonical comparison with the adaptive references (Section 4.3; Figure 3, Tables D.1 and D.2, Appendix D.3).

Every policy is a retrieval decision per canonical test question; the served F1 is rag_f1 when it retrieves and
llm_f1 otherwise, except Self-RAG, which keeps its own answers (scored against the same gold aliases). The baseline
decisions are read from their stored outputs with the registered rules of ``benerag.baselines.registry``
(``benerag.baselines.canonical``); BeneRAG is the seed-42 router at its validation threshold (tau = 0.57).

Per-dataset CIs (Figure 3, Table D.2) bootstrap questions within each dataset (B = 10,000, one ``default_rng(42)``
stream shared by the three datasets in order, 250 replicates per draw). The F1 gains of BeneRAG over Adaptive-RAG,
SKR, Rowen and the information-need probability router (pooled) and over Adaptive-RAG on HotpotQA (gains paragraph
of Appendix D.3) are question-level paired bootstraps (B = 10,000, seed 42).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np

from benerag.baselines.evaluation import BaselineResult, gain_columns, paired_gains
from benerag.metrics import UTILITY_ALPHA, u_call
from benerag.router.frame import SOURCE_DATASETS
from benerag.stats import CI_PERCENTILES, BootstrapCI, bootstrap_index_stream

METHOD_LABELS = {
    "always_llm": "Always LLM",
    "always_rag": "Always RAG",
    "self_rag": "Self-RAG",
    "seakr": "SeaKR",
    "rowen": "Rowen",
    "adaptive_rag": "Adaptive-RAG",
    "skr": "SKR",
    "info_need_probability": "Information need",
    "info_need_yes_no": "Information need (Yes/No)",
    "benerag": "BeneRAG",
}
FIGURE_METHODS = ("Always LLM", "Always RAG", "Self-RAG", "SeaKR", "Rowen", "Adaptive-RAG", "SKR", "BeneRAG")
# Policies whose F1 difference to BeneRAG Appendix D.3 reports, pooled and on one dataset.
GAIN_POLICIES = {"pooled": ("adaptive_rag", "skr", "rowen", "info_need_probability"), "hotpot_qa": ("adaptive_rag",)}
PER_DATASET_CHUNK = 250

Items = dict[str, tuple[np.ndarray, np.ndarray]]


def policy_items(results: Mapping[str, BaselineResult]) -> Items:
    """Served F1 and decision vectors of every policy, keyed by display label."""
    return {METHOD_LABELS.get(name, name): (r.served_f1, np.asarray(r.decisions, float)) for name, r in results.items()}


def pooled_rows(items: Items, alpha: float = UTILITY_ALPHA) -> dict[str, dict[str, float]]:
    """Pooled F1, RR and U_call (Eq. (7)) of every method (Table D.1)."""
    return {
        name: {"f1": float(f1.mean()), "rr": float(rr.mean()), "u": float(u_call(f1.mean(), rr.mean(), alpha))}
        for name, (f1, rr) in items.items()
    }


class DatasetRow(TypedDict):
    n: int
    f1: float
    rr: float
    u: float
    f1_ci: list[float]
    u_ci: list[float]


def per_dataset_rows(
    items: Items,
    datasets: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = UTILITY_ALPHA,
    names: Sequence[str] = FIGURE_METHODS,
) -> dict[str, dict[str, DatasetRow]]:
    """Per-dataset F1 / RR / U_call with question-bootstrap CIs (Figure 3, Table D.2; one generator for all
    datasets, in order)."""
    rng = np.random.default_rng(seed)
    present = [m for m in names if m in items]
    out: dict[str, dict[str, DatasetRow]] = {}
    for ds in SOURCE_DATASETS:
        mask = datasets == ds
        n = int(mask.sum())
        arrays = {m: (items[m][0][mask], items[m][1][mask]) for m in present}
        draws = {m: ([], []) for m in present}
        for idx in bootstrap_index_stream(rng, n, n_boot, PER_DATASET_CHUNK):
            for m, (f1, rr) in arrays.items():
                f1_rep = f1[idx].mean(axis=1)
                draws[m][0].append(f1_rep)
                draws[m][1].append(u_call(f1_rep, rr[idx].mean(axis=1), alpha))
        out[ds] = {
            m: {
                "n": n,
                "f1": float(f1.mean()),
                "rr": float(rr.mean()),
                "u": float(u_call(f1.mean(), rr.mean(), alpha)),
                "f1_ci": np.percentile(np.concatenate(draws[m][0]), list(CI_PERCENTILES)).tolist(),
                "u_ci": np.percentile(np.concatenate(draws[m][1]), list(CI_PERCENTILES)).tolist(),
            }
            for m, (f1, rr) in arrays.items()
        }
    return out


def benerag_gains(
    benerag: BaselineResult,
    results: Mapping[str, BaselineResult],
    datasets: np.ndarray,
    policies: Mapping[str, Sequence[str]] = GAIN_POLICIES,
) -> dict[str, dict[str, BootstrapCI]]:
    """F1 gains of Appendix D.3: paired bootstrap of BeneRAG minus each listed policy, pooled or on one dataset."""
    out = {}
    for scope, names in policies.items():
        columns = {}
        for name in (n for n in names if n in results):
            label = f"BeneRAG - {METHOD_LABELS.get(name, name)}"
            columns[f"{label} F1"] = gain_columns(benerag, results[name], label)[f"{label} F1"]
        out[scope] = paired_gains(columns, None if scope == "pooled" else datasets == scope)
    return out


class ComparisonReport(TypedDict):
    n: int
    thresholds: dict[str, float]
    pooled: dict[str, dict[str, float]]
    per_dataset: dict[str, dict[str, DatasetRow]]
    gains: dict[str, dict[str, BootstrapCI]]


def comparison_report(
    results: Mapping[str, BaselineResult], benerag: BaselineResult, datasets: np.ndarray
) -> ComparisonReport:
    """Table D.1 rows of every policy, Figure 3 / Table D.2 per-dataset rows and the gains of Appendix D.3."""
    every = {**results, "benerag": benerag}
    items = policy_items(every)
    return {
        "n": len(datasets),
        "thresholds": {METHOD_LABELS.get(k, k): r.tau for k, r in every.items() if r.tau is not None},
        "pooled": pooled_rows(items),
        "per_dataset": per_dataset_rows(items, datasets),
        "gains": benerag_gains(benerag, results, datasets),
    }


def figure_data(report: ComparisonReport) -> dict:
    """Input of Figure 3: the per-dataset rows, the pooled rows of the plotted methods and the thresholds."""
    pooled = report["pooled"]
    return {
        "per_dataset": report["per_dataset"],
        "pooled": {m: pooled[m] for m in FIGURE_METHODS if m in pooled},
        "thresholds": report["thresholds"],
        "n": report["n"],
    }
