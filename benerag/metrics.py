"""Policy and ranking metrics: F1, EM, RR, U_call (Section 4.1, Eq. (7); Appendix A.2, Eq. (9)) and AUROC.

A policy is a boolean decision r(q) per question (Eq. (6)): True serves the retrieval answer a_1(q), False the
no-retrieval answer a_0(q). U_call = F1 - alpha * RR with alpha = 0.1 (Eq. (7)) is the mean of the per-question
utility u_i = F1_i - alpha r_i of Eq. (9). Benefit AUROC is measured against z_ben for every estimator, correctness
AUROC against the low-quality label z_cor (Section 4.1, Appendix D.1). AUROC is scikit-learn's ``roc_auc_score``
(tied scores count one half).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import overload

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score

from benerag.labels import correctness_label

UTILITY_ALPHA = 0.1

Outcomes = Mapping[str, ArrayLike] | pd.DataFrame


def served(decisions: ArrayLike, no_retrieval: ArrayLike, retrieval: ArrayLike) -> np.ndarray:
    """Per-question value of the answer a policy serves."""
    return np.where(np.asarray(decisions, dtype=bool), retrieval, no_retrieval)


@overload
def u_call(f1: float, rr: float, alpha: float = UTILITY_ALPHA) -> float: ...


@overload
def u_call(f1: np.ndarray, rr: np.ndarray, alpha: float = UTILITY_ALPHA) -> np.ndarray: ...


def u_call(f1: float | np.ndarray, rr: float | np.ndarray, alpha: float = UTILITY_ALPHA) -> float | np.ndarray:
    """Call-adjusted utility U_call = F1 - alpha * RR, alpha = 0.1 (Eq. (7))."""
    return f1 - alpha * rr


def per_question_utility(served_f1: ArrayLike, decisions: ArrayLike, alpha: float = UTILITY_ALPHA) -> np.ndarray:
    """Per-question utility u_i = F1_i - alpha r_i (Eq. (9)) of the served F1 and the retrieval decisions; paired
    U_call differences bootstrap the difference of two such vectors."""
    return np.asarray(served_f1, dtype=float) - alpha * np.asarray(decisions, dtype=bool)


def policy_metrics(decisions: ArrayLike, outcomes: Outcomes, alpha: float = UTILITY_ALPHA) -> dict[str, float]:
    """F1, EM (when ``llm_em`` / ``rag_em`` are given), RR, U_call (Eq. (7)) and the retrieval calls of a policy."""
    use = np.asarray(decisions, dtype=bool)
    f1 = float(served(use, outcomes["llm_f1"], outcomes["rag_f1"]).mean())
    rr = float(use.mean())
    out = {"F1": f1, "RR": rr, "U_call": u_call(f1, rr, alpha), "n_invoke": int(use.sum())}
    if "llm_em" in outcomes and "rag_em" in outcomes:
        out["EM"] = float(served(use, outcomes["llm_em"], outcomes["rag_em"]).mean())
    return out


def fixed_policy_metrics(outcomes: Outcomes, alpha: float = UTILITY_ALPHA) -> dict[str, dict[str, float]]:
    """Always LLM and Always RAG (Appendix D.3) and the outcome oracle F1 (the larger branch F1 of every question)."""
    n = len(np.asarray(outcomes["llm_f1"]))
    oracle_f1 = float(np.maximum(np.asarray(outcomes["rag_f1"], float), np.asarray(outcomes["llm_f1"], float)).mean())
    return {
        "Always LLM": policy_metrics(np.zeros(n, bool), outcomes, alpha),
        "Always RAG": policy_metrics(np.ones(n, bool), outcomes, alpha),
        "Oracle": {"F1": oracle_f1},
    }


def auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """Area under the ROC curve; higher scores should mean label 1."""
    return float(roc_auc_score(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)))


def benefit_auroc(benefit_labels: ArrayLike, scores: ArrayLike) -> float:
    """Benefit AUROC: AUROC of a score against z_ben of Eq. (3) (Section 4.1)."""
    return auroc(benefit_labels, scores)


def correctness_auroc(llm_f1: ArrayLike, scores: ArrayLike) -> float:
    """Correctness AUROC: AUROC of a score against the low-quality label z_cor = 1[y0 < 0.5] of Eq. (10)."""
    return auroc(correctness_label(llm_f1), scores)


def weighted_mann_whitney(scores: ArrayLike, labels: ArrayLike, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Mann-Whitney U (tied scores count one half) and positives x negatives for every row of a
    (replicates x n) weight matrix such as bootstrap counts; U / pairs is the AUROC of the reweighted sample.

    Sums of U and of positives x negatives over strata give a pooled within-stratum AUROC (U / pairs), e.g. the
    within-decile AUROC of the question-conditioned observation controls (Appendix F.2).
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))[:, order]
    pos = w * np.asarray(labels)[order].astype(np.float64)
    neg = w - pos
    pos_groups = np.add.reduceat(pos, starts, axis=1)
    neg_groups = np.add.reduceat(neg, starts, axis=1)
    neg_before = np.cumsum(neg_groups, axis=1) - neg_groups
    return (pos_groups * (neg_before + 0.5 * neg_groups)).sum(1), pos_groups.sum(1) * neg_groups.sum(1)
