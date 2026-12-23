"""Decisions of baseline policies and paired gains over them (Tables D.1 and D.2; Eq. (7); Appendix A.3).

A baseline result holds its per-question decisions and served F1, from which F1, RR and U_call (Eq. (7),
alpha = 0.1) follow; per-question paired differences use the question bootstrap of Appendix A.3 (B = 10,000,
seed 42).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from benerag.baselines.registry import DecisionRule
from benerag.metrics import UTILITY_ALPHA, served
from benerag.stats import BootstrapCI, paired_bootstrap_ci


@dataclass
class BaselineResult:
    """Decisions of one policy on the test split and the F1 it serves per question."""

    name: str
    tau: float | None
    decisions: np.ndarray
    served_f1: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)

    def metrics(self, alpha: float = UTILITY_ALPHA) -> dict[str, float]:
        """F1, RR and U_call (Eq. (7)) of the policy."""
        f1, rr = float(self.served_f1.mean()), float(np.asarray(self.decisions, dtype=bool).mean())
        return {"F1": f1, "RR": rr, "U_call": f1 - alpha * rr}


def per_question_f1(decisions: np.ndarray, outcomes: pd.DataFrame | Mapping[str, ArrayLike]) -> np.ndarray:
    """Per-question F1 a policy serves: rag_f1 where it retrieves, llm_f1 otherwise."""
    return served(
        decisions, np.asarray(outcomes["llm_f1"], dtype=float), np.asarray(outcomes["rag_f1"], dtype=float)
    ).astype(float)


def evaluate_rule(
    name: str,
    rule: DecisionRule,
    test_scores: ArrayLike,
    test: pd.DataFrame,
    val_scores: ArrayLike | None = None,
    val: pd.DataFrame | None = None,
    outcomes: Mapping[str, ArrayLike] | None = None,
    alpha: float = UTILITY_ALPHA,
) -> BaselineResult:
    """Threshold (fixed or validation-selected) and decisions of a baseline.

    ``outcomes`` overrides the branch outcomes of ``test`` (Self-RAG is scored on its own answers).
    """
    tau = rule.select(val_scores, None if val is None else val["llm_f1"], None if val is None else val["rag_f1"], alpha)
    use = rule.decide(test_scores, tau)
    return BaselineResult(name, float(tau), use, per_question_f1(use, test if outcomes is None else outcomes))


def utility_terms(served_f1: np.ndarray, decisions: np.ndarray, alpha: float = UTILITY_ALPHA) -> np.ndarray:
    """Per-question utility u_i = F1_i - alpha r_i (Eq. (9))."""
    return served_f1 - alpha * np.asarray(decisions, dtype=bool)


def gain_columns(
    reference: BaselineResult, other: BaselineResult, label: str, alpha: float = UTILITY_ALPHA
) -> dict[str, np.ndarray]:
    """Per-question F1 and U_call differences reference - other."""
    return {
        f"{label} F1": reference.served_f1 - other.served_f1,
        f"{label} U": (
            utility_terms(reference.served_f1, reference.decisions, alpha)
            - utility_terms(other.served_f1, other.decisions, alpha)
        ),
    }


def paired_gains(columns: Mapping[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, BootstrapCI]:
    """Paired question bootstrap (Appendix A.3; B = 10,000, seed 42) of each difference, optionally on a subset."""
    if mask is None:
        return paired_bootstrap_ci(dict(columns))
    return paired_bootstrap_ci({k: np.asarray(v)[mask] for k, v in columns.items()})
