"""Frozen-policy transfer gain over router training seeds (Appendix H.1, five-seed paragraph; seeds of Appendix G.4).

Each training seed's router is frozen at its own source-validation threshold and applied to a target; the per-seed
Delta F1 vs the target's Always RAG is computed without rounding, then summarized by the seed mean, sample SD
(ddof 1), two-sided one-sample t-test against zero and the number of positive seeds.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from benerag.policy import invoke
from benerag.router import SEEDS as SEEDS
from benerag.stats import mean_sd, seed_ttest


def frozen_gain(llm_f1: ArrayLike, rag_f1: ArrayLike, scores: ArrayLike, tau: float) -> float:
    """Delta F1 of the frozen policy score > tau (Eq. (6)) vs Always RAG."""
    llm, rag = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    return float((np.where(invoke(scores, tau), rag, llm) - rag).mean())


def seed_summary(llm_f1: ArrayLike, rag_f1: ArrayLike, scores_by_seed: Mapping[int, ArrayLike],
                 taus: Mapping[int, float]) -> dict[str, object]:
    """Across-seed mean and SD of Delta F1, the seed t-test p-value and the number of positive seeds."""
    d_f1 = np.array([frozen_gain(llm_f1, rag_f1, scores, taus[seed]) for seed, scores in scores_by_seed.items()])
    mean, sd = mean_sd(d_f1)
    return {"dF1_mean": mean, "dF1_sd": sd, "p_two_sided": seed_ttest(d_f1)[1], "n_pos": int((d_f1 > 0).sum())}
