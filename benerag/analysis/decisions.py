"""Frozen pooled-threshold decisions r(q) of a trained router on the test split (Eq. (6), tau of Appendix C.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from benerag.io import ScoreRegistry
from benerag.paths import run_stem
from benerag.policy import select_threshold
from benerag.router import REFERENCE_SEED


def frozen_decisions(
    registry: ScoreRegistry,
    val: pd.DataFrame,
    test: pd.DataFrame,
    estimator: str = "benerag",
    seed: int = REFERENCE_SEED,
    tag: str = "",
    rule: str = "grid",
) -> tuple[np.ndarray, float]:
    """Test decisions score > tau with tau the first maximizer of validation U_call, and that tau."""
    stem = run_stem(estimator, seed, tag)
    tau = select_threshold(registry.scores(stem, "val", val["qid"]), val["llm_f1"], val["rag_f1"], rule=rule)
    return registry.scores(stem, "test", test["qid"]) > tau, tau
