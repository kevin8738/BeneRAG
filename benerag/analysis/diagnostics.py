"""Supervision and trigger diagnostics: Table 7, Table D.1 rows, Figure 2(a) and Appendices D.1-D.2 (Section 4.2).

Every row is evaluated at its own validation operating point: the threshold rule of the row is applied to its
validation scores and the frozen threshold to its test scores (retrieve iff score > tau, Eq. (6)). Correctness AUROC
is measured against z_cor = 1[y0 < 0.5] (Eq. (10)) and benefit AUROC against z_ben (Eq. (3)). The validation
RR-matched F-C row uses the threshold whose validation RR is closest to BeneRAG's (Appendix D.1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from benerag.analysis.sources import trigger_scores
from benerag.io import ScoreRegistry
from benerag.metrics import benefit_auroc, correctness_auroc, policy_metrics
from benerag.paths import run_stem
from benerag.policy import rate_matched_threshold, select_threshold
from benerag.router import REFERENCE_SEED


def operating_point(test_scores: np.ndarray, test: pd.DataFrame, tau: float) -> dict[str, float]:
    """F1, EM, RR, U_call, invocations and both AUROCs of the policy score > tau on the test rows."""
    row = {"tau": float(tau), **policy_metrics(test_scores > tau, test)}
    row["correctness_AUROC"] = correctness_auroc(test["llm_f1"], test_scores)
    row["benefit_AUROC"] = benefit_auroc(test["y_benefit"], test_scores)
    return row


def validation_threshold(val_scores: np.ndarray, val: pd.DataFrame, rule: str) -> float:
    """First maximizer of validation U_call under a registered candidate rule (Appendix C.2)."""
    return select_threshold(val_scores, val["llm_f1"], val["rag_f1"], rule=rule)


@dataclass(frozen=True)
class RowSpec:
    """One diagnostic row: how its scores are obtained and how its threshold is chosen."""

    label: str
    kind: str
    estimator: str = ""
    rule: str = "grid"
    options: dict = field(default_factory=dict)


@dataclass
class DiagnosticContext:
    """Score registry, validation and test rows and the training seed of the learned rows."""

    registry: ScoreRegistry
    val: pd.DataFrame
    test: pd.DataFrame
    seed: int = REFERENCE_SEED

    def learned(self, estimator: str, part: str) -> np.ndarray:
        frame = self.val if part == "val" else self.test
        return self.registry.scores(run_stem(estimator, self.seed), part, frame["qid"])


def _learned_row(ctx: DiagnosticContext, spec: RowSpec) -> dict[str, float]:
    tau = validation_threshold(ctx.learned(spec.estimator, "val"), ctx.val, spec.rule)
    return operating_point(ctx.learned(spec.estimator, "test"), ctx.test, tau)


def _rate_matched_row(ctx: DiagnosticContext, spec: RowSpec) -> dict[str, float]:
    """Validation RR-matched row (Appendix D.1): the threshold whose validation RR is closest to the target
    estimator's validation RR at its own tau."""
    target = spec.options["target"]
    target_val = ctx.learned(target, "val")
    target_rr = float((target_val > validation_threshold(target_val, ctx.val, "grid")).mean())
    tau = rate_matched_threshold(ctx.learned(spec.estimator, "val"), target_rr)
    row = operating_point(ctx.learned(spec.estimator, "test"), ctx.test, tau)
    row["target_val_RR"] = target_rr
    return row


def _trigger_row(ctx: DiagnosticContext, spec: RowSpec) -> dict[str, float]:
    """Training-free trigger (Appendix D.2) at the threshold its rule selects on validation U_call."""
    name = spec.options["trigger"]
    tau = validation_threshold(trigger_scores(name, ctx.val), ctx.val, spec.rule)
    return operating_point(trigger_scores(name, ctx.test), ctx.test, tau)


ROW_KINDS: dict[str, Callable[[DiagnosticContext, RowSpec], dict[str, float]]] = {
    "learned": _learned_row,
    "rate_matched": _rate_matched_row,
    "trigger": _trigger_row,
}

DIAGNOSTIC_ROWS = (
    RowSpec("Q-C", "learned", "qc", "linspace200"),
    RowSpec("Q-B", "learned", "qb", "grid"),
    RowSpec("F-C", "learned", "fc", "grid"),
    RowSpec("F-B", "learned", "fb", "grid"),
    RowSpec("BeneRAG", "learned", "benerag", "grid"),
    RowSpec("F-C RR-matched", "rate_matched", "fc", options={"target": "benerag"}),
    RowSpec("Agreement trigger", "trigger", rule="midpoints", options={"trigger": "agreement"}),
    RowSpec("Confidence trigger", "trigger", rule="linspace200", options={"trigger": "confidence"}),
)


def supervision_diagnostics(registry: ScoreRegistry, val: pd.DataFrame, test: pd.DataFrame,
                            rows: tuple[RowSpec, ...] = DIAGNOSTIC_ROWS,
                            seed: int = REFERENCE_SEED) -> dict[str, dict[str, float]]:
    """Operating point and AUROCs of every diagnostic row (seed 42 learned estimators)."""
    ctx = DiagnosticContext(registry, val, test, seed)
    return {spec.label: ROW_KINDS[spec.kind](ctx, spec) for spec in rows}


def tau_rules(rows: tuple[RowSpec, ...] = DIAGNOSTIC_ROWS) -> Mapping[str, str]:
    """Human-readable threshold rule of every row (written next to the results)."""
    def describe(spec: RowSpec) -> str:
        if spec.kind == "rate_matched":
            return f"paper grid, validation RR closest to {spec.options['target']}"
        return f"{spec.rule} on validation U_call"
    return {spec.label: describe(spec) for spec in rows}
