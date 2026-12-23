"""Exact-budget diagnostics: Table 8, Figure 2(b), Table 9 and five-seed budget results (Appendices D.1, G.4).

At budget b a router retrieves for its own top round(b N) questions by score (Appendix D.1; seeded random tie
breaking, a fresh ``default_rng(42)`` per score vector). Paired differences between two routers keep both decision
vectors fixed and bootstrap the per-question F1 difference (Appendix A.3: B = 10,000, ``default_rng(42)``,
percentile 95% CI). Seeds 42-46 give the five-seed mean differences of Section 4.2 and Appendices D.1 and G.4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from benerag.analysis.sources import trigger_scores
from benerag.io import ScoreRegistry
from benerag.paths import run_stem
from benerag.policy import BUDGETS, budget_label, exact_budget_masks
from benerag.router import REFERENCE_SEED, SEEDS
from benerag.stats import BootstrapCI, paired_bootstrap_ci, seed_bootstrap_summary

BUDGET_KEYS = tuple(f"F1@{budget_label(b)}" for b in BUDGETS)

# Table 8 rows: learned estimators (seed 42), the confidence trigger and the outcome oracle.
LEARNED_ROWS = (("Q-C", "qc"), ("Q-B", "qb"), ("F-C", "fc"), ("F-B", "fb"), ("BeneRAG", "benerag"))
TRIGGER_ROWS = (("Confidence trigger", "confidence"), ("Oracle", "oracle"))
# Seed-42 paired differences: Table 9 and the F-B - Q-B comparison of Section 4.2.
DIFFERENCE_PAIRS = (("BeneRAG - F-C", "benerag", "fc"), ("F-B - F-C", "fb", "fc"), ("F-B - Q-B", "fb", "qb"))
# Five-seed mean differences (Abstract, Appendix G.4) and the five-seed Q-B - F-C summary (Section 4.2, Appendix D.1).
FIVE_SEED_PAIRS = (("BeneRAG - F-C", "benerag", "fc"), ("F-B - F-C", "fb", "fc"))
SEED_SUMMARY_PAIRS = (("Q-B - F-C", "qb", "fc"),)
# Run tag of the separately trained within-environment F-B control (Appendix D.1, text after Table 9).
SAME_DEVICE_FB_TAG = "same-device"


def budget_key(budget: float) -> str:
    """Column name of a budget, e.g. 0.5 -> 'F1@50%'."""
    return f"F1@{budget_label(budget)}"


def served_at_budgets(scores: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray) -> dict[str, np.ndarray]:
    """Per-question F1 of the served answer at every exact budget."""
    return {budget_key(b): np.where(mask, rag_f1, llm_f1) for b, mask in exact_budget_masks(scores).items()}


def budget_row(scores: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray) -> dict[str, float]:
    """F1 at the exact budgets (one Table 8 row)."""
    return {k: float(v.mean()) for k, v in served_at_budgets(scores, llm_f1, rag_f1).items()}


def paired_budget_differences(
    scores_a: np.ndarray, scores_b: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray, n_boot: int = 10_000
) -> dict[str, BootstrapCI]:
    """Mean and paired-bootstrap CI of F1(a) - F1(b) at every exact budget (decisions fixed)."""
    served_a = served_at_budgets(scores_a, llm_f1, rag_f1)
    served_b = served_at_budgets(scores_b, llm_f1, rag_f1)
    return paired_bootstrap_ci({k: served_a[k] - served_b[k] for k in BUDGET_KEYS}, n_boot=n_boot)


def five_seed_differences(
    served_a: Mapping[int, Mapping[str, np.ndarray]], served_b: Mapping[int, Mapping[str, np.ndarray]]
) -> dict[str, float]:
    """Mean over seeds of the seed-matched mean per-question F1 difference at each budget."""
    return {
        k: float(np.array([float((served_a[s][k] - served_b[s][k]).mean()) for s in served_a]).mean())
        for k in BUDGET_KEYS
    }


def seed_budget_summary(
    served_a: Mapping[int, Mapping[str, np.ndarray]],
    served_b: Mapping[int, Mapping[str, np.ndarray]],
    keys: Sequence[str] = BUDGET_KEYS,
) -> dict[str, dict[str, object]]:
    """Five-seed exact-budget comparison with per-seed and pooled question-bootstrap CIs (Q-B - F-C, Appendix D.1):
    mean difference, positive seeds, seed t-test p, per-seed CIs and the pooled CI of the seed-mean difference.

    The pooled CI bootstraps the per-question seed-mean difference (an extra column); replicates are drawn 500 at a
    time and averaged over the resampled rows.
    """
    seeds = sorted(served_a)
    out: dict[str, dict[str, object]] = {}
    for k in keys:
        summary = seed_bootstrap_summary(
            {s: served_a[s][k] - served_b[s][k] for s in seeds}, chunk=500, reducer="gather_rows"
        )
        out[k] = {
            "mean": summary.mean,
            "n_positive": summary.n_positive,
            "p_two_sided": summary.p_two_sided,
            "per_seed_ci95": summary.per_seed_ci95,
            "pooled_ci95": summary.pooled_ci95,
        }
    return out


def exact_budget_tables(
    registry: ScoreRegistry, test: pd.DataFrame, seeds: Sequence[int] = SEEDS, n_boot: int = 10_000
) -> dict[str, object]:
    """Table 8 (seed-42 rows, confidence trigger, oracle), Table 9 (seed-42 paired differences with CIs; BeneRAG
    minus the within-environment F-B control), the seed-42 F-B - Q-B differences of Section 4.2, the five-seed mean
    differences (Abstract, Appendix G.4) and the five-seed Q-B - F-C summary (Section 4.2, Appendix D.1)."""
    llm, rag = test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float)
    cache: dict[str, np.ndarray] = {}

    def scores(estimator: str, seed: int, tag: str = "") -> np.ndarray:
        stem = run_stem(estimator, seed, tag)
        if stem not in cache:
            cache[stem] = registry.scores(stem, "test", test["qid"])
        return cache[stem]

    rows = {label: budget_row(scores(est, REFERENCE_SEED), llm, rag) for label, est in LEARNED_ROWS}
    rows.update({label: budget_row(trigger_scores(name, test), llm, rag) for label, name in TRIGGER_ROWS})
    differences = {
        label: paired_budget_differences(scores(a, REFERENCE_SEED), scores(b, REFERENCE_SEED), llm, rag, n_boot)
        for label, a, b in DIFFERENCE_PAIRS
    }
    differences["BeneRAG - F-B (same device)"] = paired_budget_differences(
        scores("benerag", REFERENCE_SEED), scores("fb", REFERENCE_SEED, SAME_DEVICE_FB_TAG), llm, rag, n_boot
    )
    estimators = {e for pairs in (FIVE_SEED_PAIRS, SEED_SUMMARY_PAIRS) for _, a, b in pairs for e in (a, b)}
    served = {est: {s: served_at_budgets(scores(est, s), llm, rag) for s in seeds} for est in sorted(estimators)}
    seed_diffs = {label: five_seed_differences(served[a], served[b]) for label, a, b in FIVE_SEED_PAIRS}
    summaries = {label: seed_budget_summary(served[a], served[b]) for label, a, b in SEED_SUMMARY_PAIRS}
    return {
        "budget_F1": rows,
        "paired_differences": differences,
        "five_seed_differences": seed_diffs,
        "five_seed_summaries": summaries,
    }
