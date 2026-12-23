"""Generator-transfer study (Tables 4 and 17; Tables H.1 and H.2; Appendix H.6) on the source and the six targets.

frozen         operating point of BeneRAG at the source threshold on the source and every target (F1, RR, AUROC,
               Delta F1 / Delta U_call with CIs; Tables 4 and 17)
budgets        on every target, BeneRAG minus the common F-C router at exact 30/50/70% budgets (Table H.1) and
               minus Q-B at 50% (Appendix H.6), with the counts of positive point estimates and CIs
recalibration  on every target, frozen / U_call / F1-preservation thresholds on 50 random 2,000-question
               calibration splits (Table H.2)
headroom       on every target, oracle F1 minus Always RAG F1 (Appendix H.6)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from benerag.policy import BUDGETS
from benerag.stats import BootstrapCI, paired_bootstrap_ci
from benerag.transfer.budgets import budget_differences, ci_counts
from benerag.transfer.frozen import FrozenPoint, frozen_operating_point, oracle_headroom
from benerag.transfer.recalibration import (
    N_CALIBRATION,
    N_SPLITS,
    calibration_splits,
    recalibration_rules,
    summarize_rules,
)

ROUTER = "benerag"
# Reported comparisons: (other router, budgets) of BeneRAG minus that router.
COMPARISONS: dict[str, tuple[float, ...]] = {"fc": BUDGETS, "qb": (0.5,)}


@dataclass
class Instance:
    """Outcomes and router scores of one generator on the evaluation questions."""

    name: str
    llm_f1: np.ndarray
    rag_f1: np.ndarray
    scores: dict[str, np.ndarray]


def comparison_key(other: str) -> str:
    """Display key of a comparison, e.g. ``benerag - fc``."""
    return f"{ROUTER} - {other}"


BudgetComparisons = dict[str, dict[str, BootstrapCI]]


class TransferStudy(TypedDict):
    tau: float
    instances: list[str]
    frozen: dict[str, FrozenPoint]
    budgets: dict[str, BudgetComparisons]
    budget_counts: dict[str, dict[str, int]]
    recalibration: dict[str, dict[str, dict[str, float]]]
    headroom: dict[str, float]


def _budgets(target: Instance) -> BudgetComparisons:
    """The reported exact-budget differences of one target, bootstrapped together (shared replicates)."""
    diffs = {
        (comparison_key(other), label): diff
        for other, budgets in COMPARISONS.items()
        for label, diff in budget_differences(
            target.llm_f1, target.rag_f1, target.scores[ROUTER], target.scores[other], budgets
        ).items()
    }
    cis = paired_bootstrap_ci({f"{key} @ {label}": diff for (key, label), diff in diffs.items()})
    out: BudgetComparisons = {}
    for key, label in diffs:
        out.setdefault(key, {})[label] = cis[f"{key} @ {label}"]
    return out


def generator_transfer_study(
    source: Instance, targets: Sequence[Instance], tau: float, n_cal: int = N_CALIBRATION, n_splits: int = N_SPLITS
) -> TransferStudy:
    """All sections of the study for BeneRAG frozen at the source threshold ``tau``."""
    splits = calibration_splits(len(source.llm_f1), n_splits)
    budgets = {t.name: _budgets(t) for t in targets}
    return {
        "tau": tau,
        "instances": [source.name, *(t.name for t in targets)],
        "frozen": {
            i.name: frozen_operating_point(i.llm_f1, i.rag_f1, i.scores[ROUTER], tau) for i in (source, *targets)
        },
        "budgets": budgets,
        "budget_counts": {
            key: ci_counts(cell for b in budgets.values() for cell in b[key].values())
            for key in map(comparison_key, COMPARISONS)
        },
        "recalibration": {
            t.name: summarize_rules(recalibration_rules(t.llm_f1, t.rag_f1, t.scores[ROUTER], splits, tau, n_cal))
            for t in targets
        },
        "headroom": {t.name: oracle_headroom(t.llm_f1, t.rag_f1) for t in targets},
    }
