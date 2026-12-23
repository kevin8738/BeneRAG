"""Dataset-specific threshold diagnostic (Appendix C.2).

The pooled policy uses one tau selected on all validation rows. The diagnostic selects a tau on each dataset's
validation rows (same threshold rule: first maximizer of validation U_call on 0.02, ..., 0.94) and applies it to that
dataset's test rows. The F1 and U_call differences (dataset-specific minus pooled) are bootstrapped over the 10,000
test questions with shared replicates (B = 10,000, ``default_rng(42)``, bootstrap counts).
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd

from benerag.metrics import per_question_utility
from benerag.policy import select_threshold
from benerag.router.frame import SOURCE_DATASETS
from benerag.stats import BootstrapCI, bootstrap_means, percentile_ci


class ThresholdComparison(TypedDict):
    tau_pooled: float
    tau_dataset: dict[str, float]
    RR_pooled: float
    RR_dataset: float
    dF1: BootstrapCI
    dU_call: BootstrapCI


def per_dataset_threshold(
    val_scores: np.ndarray, test_scores: np.ndarray, val: pd.DataFrame, test: pd.DataFrame
) -> ThresholdComparison:
    """Pooled and dataset-specific taus of one router, the test RR of both policies and the paired F1 and U_call
    differences with their CIs."""
    vds, tds = val["dataset"].to_numpy(str), test["dataset"].to_numpy(str)
    llm, rag = test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float)
    tau_pooled = select_threshold(val_scores, val["llm_f1"], val["rag_f1"])
    use_pooled = test_scores > tau_pooled
    use_dataset = np.zeros(len(test_scores), bool)
    tau_dataset = {}
    for ds in SOURCE_DATASETS:
        vm, tm = vds == ds, tds == ds
        tau = select_threshold(val_scores[vm], val["llm_f1"][vm], val["rag_f1"][vm])
        tau_dataset[ds] = round(tau, 2)
        use_dataset[tm] = test_scores[tm] > tau
    f1_pooled, f1_dataset = np.where(use_pooled, rag, llm), np.where(use_dataset, rag, llm)
    diffs = {
        "dF1": f1_dataset - f1_pooled,
        "dU_call": per_question_utility(f1_dataset, use_dataset) - per_question_utility(f1_pooled, use_pooled),
    }
    replicates = bootstrap_means(np.column_stack(list(diffs.values())), reducer="counts")
    intervals: dict[str, BootstrapCI] = {
        name: {"mean": float(values.mean()), "ci95": percentile_ci(replicates[:, j])}
        for j, (name, values) in enumerate(diffs.items())
    }
    return {
        "tau_pooled": round(tau_pooled, 2),
        "tau_dataset": tau_dataset,
        "RR_pooled": float(use_pooled.mean()),
        "RR_dataset": float(use_dataset.mean()),
        "dF1": intervals["dF1"],
        "dU_call": intervals["dU_call"],
    }
