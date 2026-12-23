"""Baseline name -> decision rule (operating points of Table D.1; Appendices D.3 and D.4).

Every baseline turns one per-question score into a retrieval decision, either with a fixed threshold (Self-RAG's own
rule, SeaKR delta = -6, Rowen z_cl < 0.6, the direct information-need Yes/No decision) or with a threshold chosen on
validation as the first maximizer of U_call = F1 - 0.1 RR (Eq. (7)) over the method's own candidate grid
(Adaptive-RAG, SKR, information-need probability). Threshold selection uses ``benerag.policy.select_threshold``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from benerag.baselines import adaptive_rag, info_need, rowen, seakr, selfrag, skr
from benerag.metrics import UTILITY_ALPHA
from benerag.policy import invoke, select_threshold


def _below(scores: ArrayLike, tau: float) -> np.ndarray:
    return np.asarray(scores, dtype=float) < tau


COMPARISONS: dict[str, Callable[[ArrayLike, float], np.ndarray]] = {"above": invoke, "below": _below}


@dataclass(frozen=True)
class DecisionRule:
    """How a baseline maps its score to retrieval decisions: retrieve when the score is ``above`` / ``below`` the
    threshold, which is fixed or chosen on validation over the rule's ``candidates``."""

    retrieve_if: str
    threshold: float | None = None
    candidates: Callable[[np.ndarray], np.ndarray] | None = None

    def select(
        self,
        val_scores: ArrayLike | None = None,
        llm_f1: ArrayLike | None = None,
        rag_f1: ArrayLike | None = None,
        alpha: float = UTILITY_ALPHA,
    ) -> float:
        """The fixed threshold, or the validation U_call maximizer over the rule's candidates."""
        if self.threshold is not None:
            return self.threshold
        if self.candidates is None:
            raise ValueError("A decision rule needs a fixed threshold or candidate grid")
        if val_scores is None or llm_f1 is None or rag_f1 is None:
            raise ValueError("Threshold selection requires validation scores and both branch F1 arrays")
        scores = np.asarray(val_scores, dtype=float)
        return select_threshold(scores, llm_f1, rag_f1, alpha=alpha, candidates=self.candidates(scores))

    def decide(self, scores: ArrayLike, tau: float) -> np.ndarray:
        """Retrieval decisions at threshold ``tau``."""
        return COMPARISONS[self.retrieve_if](scores, tau)


BASELINES: dict[str, DecisionRule] = {
    # Self-RAG: retrieval reflection-token probability.
    "self_rag": DecisionRule("above", threshold=selfrag.RETRIEVE_THRESHOLD),
    # SeaKR: Gram log-determinant uncertainty of three probe states.
    "seakr": DecisionRule("above", threshold=seakr.UNCERTAINTY_DELTA),
    # Rowen: cross-lingual consistency z_cl.
    "rowen": DecisionRule("below", threshold=rowen.CONSISTENCY_THRESHOLD),
    # Adaptive-RAG: T5 classifier P(retrieve).
    "adaptive_rag": DecisionRule("above", candidates=adaptive_rag.tau_candidates),
    # SKR: BERT classifier P(retrieve).
    "skr": DecisionRule("above", candidates=skr.tau_candidates),
    # Information need, probability prompt: verbalized need probability.
    "info_need_probability": DecisionRule("above", candidates=info_need.tau_candidates),
    # Information need, Yes/No prompt: Yes (1) / No (0) answer.
    "info_need_yes_no": DecisionRule("above", threshold=0.5),
}


def decision_rule(name: str) -> DecisionRule:
    """Decision rule of a registered baseline."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; registered: {sorted(BASELINES)}")
    return BASELINES[name]
