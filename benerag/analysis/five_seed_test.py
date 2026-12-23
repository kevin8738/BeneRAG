"""Five-seed test evaluation of BeneRAG at its validation thresholds (Appendix G.4; Abstract, Sections 4.1 and 4.3).

For each training seed 42-46 the BeneRAG router uses the threshold rule of Appendix C.2 (first maximizer of
validation U_call on 0.02, ..., 0.94) and is evaluated on the canonical test split: F1, RR, U_call and the gain over
Always RAG. Across seeds: mean and sample SD of F1, mean RR and U_call, the mean gain and the pooled question-bootstrap
CI of the seed-mean gain (the same resampled questions for every seed; B = 10,000, ``default_rng(42)``, bootstrap
counts). Also reported: the test benefit-label rate (Section 4.1) and the seed-42 Q-B threshold of the 200-point
linspace rule, the one-shot setting the caption of Table D.1 distinguishes from the grid threshold of Q-B.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import pandas as pd

from benerag.io import ScoreRegistry
from benerag.metrics import policy_metrics
from benerag.paths import run_stem
from benerag.policy import select_threshold
from benerag.router import REFERENCE_SEED, SEEDS
from benerag.stats import bootstrap_means, mean_sd, percentile_ci


def seed_point(
    registry: ScoreRegistry, stem: str, val: pd.DataFrame, test: pd.DataFrame
) -> tuple[dict[str, float], np.ndarray]:
    """Validation tau, test F1 / RR / U_call and gain over Always RAG of one run, and its per-question gain."""
    tau = select_threshold(registry.scores(stem, "val", val["qid"]), val["llm_f1"], val["rag_f1"])
    use = registry.scores(stem, "test", test["qid"]) > tau
    rag = test["rag_f1"].to_numpy(float)
    served = np.where(use, rag, test["llm_f1"].to_numpy(float))
    metrics = policy_metrics(use, test)
    point = {
        "tau": tau,
        "F1": metrics["F1"],
        "RR": metrics["RR"],
        "U_call": metrics["U_call"],
        "gain_vs_always_rag": metrics["F1"] - float(rag.mean()),
    }
    return point, served - rag


class SeedEvaluation(TypedDict):
    per_seed: dict[int, dict[str, float]]
    mean_F1: float
    sd_F1: float
    mean_RR: float
    mean_U_call: float
    gain_vs_always_rag: float
    gain_pooled_ci95: list[float]
    always_rag_F1: float
    benefit_label_rate: float
    n_test: int
    qb_linspace_tau_s42: float


def five_seed_test_evaluation(
    registry: ScoreRegistry, val: pd.DataFrame, test: pd.DataFrame, seeds: Sequence[int] = SEEDS
) -> SeedEvaluation:
    """Per-seed BeneRAG operating points and the five-seed summary of Appendix G.4."""
    per_seed, gains = {}, []
    for seed in seeds:
        per_seed[seed], gain = seed_point(registry, run_stem("benerag", seed), val, test)
        gains.append(gain)
    replicates = bootstrap_means(np.column_stack(gains), reducer="counts")
    f1 = [per_seed[s]["F1"] for s in seeds]
    mean_f1, sd_f1 = mean_sd(f1)
    qb_tau = select_threshold(
        registry.scores(run_stem("qb", REFERENCE_SEED), "val", val["qid"]),
        val["llm_f1"],
        val["rag_f1"],
        rule="linspace200",
    )
    return {
        "per_seed": per_seed,
        "mean_F1": mean_f1,
        "sd_F1": sd_f1,
        "mean_RR": float(np.mean([per_seed[s]["RR"] for s in seeds])),
        "mean_U_call": float(np.mean([per_seed[s]["U_call"] for s in seeds])),
        "gain_vs_always_rag": float(np.mean([per_seed[s]["gain_vs_always_rag"] for s in seeds])),
        "gain_pooled_ci95": percentile_ci(replicates.mean(1)),
        "always_rag_F1": float(test["rag_f1"].to_numpy(float).mean()),
        "benefit_label_rate": float(test["y_benefit"].to_numpy(int).mean()),
        "n_test": len(test),
        "qb_linspace_tau_s42": qb_tau,
    }
