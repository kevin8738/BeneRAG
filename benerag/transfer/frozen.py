"""Frozen operating point on a target (Tables 4 and 17; Appendix H.6): the source router and threshold, unchanged.

Differences are against the target's own Always RAG policy, with 95% paired question-bootstrap intervals
(B = 10,000, ``default_rng(42)``). U_call = F1 - 0.1 RR, so Delta U_call = (served F1 - 0.1 use) - (rag F1 - 0.1).
All values are unrounded; reports round them.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike

from benerag.labels import benefit_label
from benerag.metrics import UTILITY_ALPHA, benefit_auroc
from benerag.policy import invoke
from benerag.stats import paired_bootstrap_ci


def _arrays(*values: ArrayLike) -> list[np.ndarray]:
    return [np.asarray(v, dtype=float) for v in values]


class FrozenPoint(TypedDict):
    always_llm_F1: float
    always_rag_F1: float
    F1: float
    RR: float
    benefit_AUROC: float
    dF1: float
    dF1_CI: list[float]
    dU: float
    dU_CI: list[float]


def frozen_operating_point(
    llm_f1: ArrayLike, rag_f1: ArrayLike, scores: ArrayLike, tau: float, alpha: float = UTILITY_ALPHA
) -> FrozenPoint:
    """Decisions score > tau (Eq. (6)): branch baselines, served F1, RR, benefit AUROC and Delta F1 / Delta U_call
    (Eq. (7)) vs Always RAG with CIs (the columns of Tables 4 and 17)."""
    llm, rag, score = _arrays(llm_f1, rag_f1, scores)
    use = invoke(score, tau)
    served = np.where(use, rag, llm)
    d_f1 = served - rag
    d_u = (served - alpha * use) - (rag - alpha)
    ci = paired_bootstrap_ci({"dF1": d_f1, "dU": d_u})
    return {
        "always_llm_F1": float(llm.mean()),
        "always_rag_F1": float(rag.mean()),
        "F1": float(served.mean()),
        "RR": float(use.mean()),
        "benefit_AUROC": benefit_auroc(benefit_label(llm, rag), score),
        "dF1": float(d_f1.mean()),
        "dF1_CI": ci["dF1"]["ci95"],
        "dU": float(d_u.mean()),
        "dU_CI": ci["dU"]["ci95"],
    }


def oracle_headroom(llm_f1: ArrayLike, rag_f1: ArrayLike) -> float:
    """Oracle F1 (better branch per question) minus Always RAG F1 (Appendix H.6, threshold-adaptation text)."""
    llm, rag = _arrays(llm_f1, rag_f1)
    return float(np.maximum(llm, rag).mean() - rag.mean())
