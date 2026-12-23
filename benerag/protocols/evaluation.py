"""Routing policies under a retrieval protocol (Tables 3, 6, 19-21, H.4 and H.5; Appendices H.3-H.5 and H.8).

Decision rule everywhere: retrieve iff score > tau (Eq. (6)); tau is the first maximizer of validation U_call
(F1 - 0.1 RR, Eq. (7)) on the grid 0.02..0.94 (Appendix C.2). A frozen router keeps the tau chosen on the canonical
validation frame; a recalibrated router re-chooses tau on the protocol's validation labels; a retrained router is
trained and thresholded on the protocol frame. Exact budgets follow Appendix D.1 (top 30/50/70% of the scores, ties
broken with a fixed seed). Differences are per-question differences of the served F1 (decisions fixed) with a paired
percentile bootstrap (Appendix A.3; B = 10,000, seed 42).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from benerag.io import ScoreSource
from benerag.metrics import UTILITY_ALPHA, auroc
from benerag.policy import BUDGETS, TIE_SEED, budget_label, exact_budget_masks, select_threshold
from benerag.stats import BootstrapCI, paired_bootstrap_ci


@dataclass
class SplitOutcomes:
    """Per-question branch F1 values (and benefit labels) of one split, in frame order."""

    qids: list[str]
    llm: np.ndarray
    rag: np.ndarray
    benefit: np.ndarray | None = None
    dataset: np.ndarray | None = None

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> SplitOutcomes:
        """Outcomes of a frame part (columns qid, llm_f1, rag_f1 and optionally y_benefit, dataset)."""
        return cls(
            qids=frame["qid"].astype(str).tolist(),
            llm=frame["llm_f1"].to_numpy(float),
            rag=frame["rag_f1"].to_numpy(float),
            benefit=frame["y_benefit"].to_numpy(int) if "y_benefit" in frame else None,
            dataset=frame["dataset"].to_numpy() if "dataset" in frame else None,
        )

    def dataset_mask(self, name: str) -> np.ndarray:
        """Select questions from a named dataset when the frame provides dataset labels."""
        if self.dataset is None:
            raise ValueError("dataset labels are required for this comparison")
        return self.dataset == name

    def subset(self, mask: np.ndarray) -> SplitOutcomes:
        """Outcomes of the masked questions."""
        benefit = None if self.benefit is None else self.benefit[mask]
        dataset = None if self.dataset is None else self.dataset[mask]
        return SplitOutcomes(
            [q for q, m in zip(self.qids, mask, strict=True) if m], self.llm[mask], self.rag[mask], benefit, dataset
        )


class Metrics(TypedDict):
    F1: float
    RR: float
    U_call: float


class PolicyMetrics(Metrics):
    n_invoke: int


class PolicyRow(Metrics):
    row: str
    kind: NotRequired[str]
    tau: NotRequired[float | None]
    AUROC: NotRequired[float]
    n_invoke: NotRequired[int]
    retrained_minus_this: NotRequired[BootstrapCI]


class OperatingPoint(PolicyMetrics):
    tau: float | None
    dF1_vs_RAG: BootstrapCI
    dU_call_vs_RAG: BootstrapCI


class RouterMetrics(PolicyMetrics):
    dF1_vs_RAG: float


# Each router adds a column named by the caller to the fixed condition fields.
ConditionRow = dict[str, str | float | RouterMetrics]
Differences = dict[str, dict[str, BootstrapCI]]


@dataclass
class Policy:
    """Decisions of one routing policy on the test questions and the F1 it serves."""

    label: str
    kind: str
    decisions: np.ndarray
    served: np.ndarray
    tau: float | None = None
    scores: np.ndarray | None = None

    def require_scores(self) -> np.ndarray:
        """Raw routing scores for ranking under a different retrieval budget."""
        if self.scores is None:
            raise ValueError(f"{self.label} requires routing scores for ranking")
        return self.scores

    def metrics(self, alpha: float = UTILITY_ALPHA) -> PolicyMetrics:
        """F1, retrieval rate, U_call and number of retrieval calls."""
        f1, rr = float(self.served.mean()), float(self.decisions.mean())
        return {"F1": f1, "RR": rr, "U_call": f1 - alpha * rr, "n_invoke": int(self.decisions.sum())}


def threshold_on(scores: np.ndarray, outcomes: SplitOutcomes) -> float:
    """Validation-selected tau (Appendix C.2: first maximizer of U_call on 0.02..0.94)."""
    return select_threshold(scores, outcomes.llm, outcomes.rag, rule="grid")


def policy_at_threshold(label: str, kind: str, scores: np.ndarray, tau: float, outcomes: SplitOutcomes) -> Policy:
    """Invocation rule of Eq. (6): retrieve iff score > tau."""
    decisions = np.asarray(scores, float) > tau
    return Policy(label, kind, decisions, np.where(decisions, outcomes.rag, outcomes.llm), tau, np.asarray(scores))


def rate_matched_decisions(scores: np.ndarray, k: int, seed: int = TIE_SEED) -> np.ndarray:
    """Retrieve for the k highest scores (ties broken by one seeded uniform draw per question).

    Gives the frozen router at a retrained router's test invocation count ("Frozen at retrained test RR", Table H.4).
    """
    scores = np.asarray(scores, float)
    order = np.lexsort((np.random.default_rng(seed).random(len(scores)), -scores))
    decisions = np.zeros(len(scores), bool)
    decisions[order[:k]] = True
    return decisions


def paired_ci(diff: np.ndarray) -> BootstrapCI:
    """Mean and paired-bootstrap 95% CI of a per-question difference."""
    return paired_bootstrap_ci({"d": diff})["d"]


def policy_row(policy: Policy, outcomes: SplitOutcomes) -> PolicyRow:
    """Table row of a policy: tau, benefit AUROC on the protocol benefit label, F1 / RR / U_call."""
    row: PolicyRow = {"row": policy.label, "kind": policy.kind, "tau": policy.tau, **policy.metrics()}
    labels = outcomes.benefit
    if policy.scores is not None and labels is not None and 0 < labels.sum() < len(labels):
        row["AUROC"] = auroc(labels, policy.scores)
    return row


def fixed_rows(outcomes: SplitOutcomes, alpha: float = UTILITY_ALPHA) -> list[PolicyRow]:
    """Always LLM and Always RAG rows."""
    llm, rag = float(outcomes.llm.mean()), float(outcomes.rag.mean())
    return [
        {"row": "Always LLM", "F1": llm, "RR": 0.0, "U_call": llm},
        {"row": "Always RAG", "F1": rag, "RR": 1.0, "U_call": rag - alpha},
    ]


@dataclass
class Condition:
    """One retrieval condition of a frozen-router table: protocol RAG F1 aligned to the test frame."""

    label: str
    rag: np.ndarray
    mask: np.ndarray | None = None


def frozen_condition_table(
    conditions: Sequence[Condition],
    test: SplitOutcomes,
    routers: Mapping[str, tuple[np.ndarray, float]],
    alpha: float = UTILITY_ALPHA,
) -> list[ConditionRow]:
    """Frozen routers (canonical tau) under each condition: RAG F1 / U_call and each router's F1 / RR / U_call and
    F1 difference to Always RAG."""
    rows = []
    for cond in conditions:
        mask = np.ones(len(test.qids), bool) if cond.mask is None else cond.mask
        scope = SplitOutcomes(test.qids, test.llm, np.asarray(cond.rag, float)).subset(mask)
        row: ConditionRow = {
            "condition": cond.label,
            "n": int(mask.sum()),
            "RAG_F1": float(scope.rag.mean()),
            "RAG_U": float(scope.rag.mean() - alpha),
        }
        for name, (scores, tau) in routers.items():
            policy = policy_at_threshold(name, "frozen", np.asarray(scores)[mask], tau, scope)
            metrics: RouterMetrics = {**policy.metrics(alpha), "dF1_vs_RAG": float((policy.served - scope.rag).mean())}
            row[name] = metrics
        rows.append(row)
    return rows


@dataclass
class RouterSet:
    """Routers of a protocol table: frozen (score source, canonical tau), common and retrained score sources."""

    frozen: Mapping[str, tuple[ScoreSource, float]]
    common: Sequence[ScoreSource] = ()
    retrained: Sequence[ScoreSource] = ()


def protocol_policies(
    val: SplitOutcomes, test: SplitOutcomes, routers: RouterSet, recalibrate: bool = True
) -> dict[str, Policy]:
    """Frozen, recalibrated (when ``recalibrate``), common and retrained policies keyed by row label."""
    policies: dict[str, Policy] = {}
    for name, (source, tau) in routers.frozen.items():
        scores_test = source.load("test", test.qids)
        policies[f"{name} frozen"] = policy_at_threshold(f"{name} frozen", "frozen", scores_test, tau, test)
        if recalibrate:
            policies[f"{name} recalibrated"] = policy_at_threshold(
                f"{name} recalibrated",
                "recalibrated",
                scores_test,
                threshold_on(source.load("val", val.qids), val),
                test,
            )
    for source in routers.common:
        scores_val, scores_test = source.load("val", val.qids), source.load("test", test.qids)
        label = f"common {source.name}"
        policies[label] = policy_at_threshold(label, "recalibrated", scores_test, threshold_on(scores_val, val), test)
    for source in routers.retrained:
        scores_val, scores_test = source.load("val", val.qids), source.load("test", test.qids)
        label = f"{source.name} retrained"
        policies[label] = policy_at_threshold(label, "retrained", scores_test, threshold_on(scores_val, val), test)
    return policies


def rate_matched_policies(
    policies: Mapping[str, Policy], pairs: Mapping[str, str], test: SplitOutcomes
) -> dict[str, tuple[str, Policy]]:
    """Frozen router at the retrieval count of a retrained router (``pairs``: retrained name -> frozen name).

    Returns ``{label: (retrained policy label, rate-matched policy)}``.
    """
    out = {}
    for retrained, frozen in pairs.items():
        source, target = policies.get(f"{frozen} frozen"), policies.get(f"{retrained} retrained")
        if source is None or target is None:
            continue
        decisions = rate_matched_decisions(source.require_scores(), int(target.decisions.sum()))
        label = f"{frozen} frozen at {retrained}-retrained RR"
        out[label] = (target.label, Policy(label, "rate-matched", decisions, np.where(decisions, test.rag, test.llm)))
    return out


def budget_f1(policies: Mapping[str, Policy], test: SplitOutcomes) -> dict[str, dict[str, float]]:
    """Exact-budget F1 (30/50/70%, Appendix D.1) of every scored policy."""
    out = {}
    for label, policy in policies.items():
        if policy.scores is None:
            continue
        masks = exact_budget_masks(policy.scores, BUDGETS)
        out[label] = {budget_label(b): float(np.where(m, test.rag, test.llm).mean()) for b, m in masks.items()}
    return out


def budget_served(policy: Policy, test: SplitOutcomes) -> dict[str, np.ndarray]:
    """Per-question served F1 of a policy's score at each exact budget."""
    masks = exact_budget_masks(policy.require_scores(), BUDGETS)
    return {budget_label(b): np.where(m, test.rag, test.llm) for b, m in masks.items()}


def pair_differences(
    policies: Mapping[str, Policy], pairs: Sequence[tuple[str, str]], alpha: float = UTILITY_ALPHA
) -> Differences:
    """Paired F1 and U_call differences between named policies at their operating points (missing pairs skipped)."""
    out = {}
    for a, b in pairs:
        if a not in policies or b not in policies:
            continue
        pa, pb = policies[a], policies[b]
        out[f"{a} - {b}"] = {
            "F1": paired_ci(pa.served - pb.served),
            "U_call": paired_ci((pa.served - alpha * pa.decisions) - (pb.served - alpha * pb.decisions)),
        }
    return out


def budget_differences(
    policies: Mapping[str, Policy], pairs: Sequence[tuple[str, str]], test: SplitOutcomes
) -> Differences:
    """Per-budget served F1 differences between policies' exact-budget decisions, with paired CIs."""
    out = {}
    for a, b in pairs:
        if a not in policies or b not in policies:
            continue
        served_a, served_b = budget_served(policies[a], test), budget_served(policies[b], test)
        out[f"{a} - {b}"] = {k: paired_ci(served_a[k] - served_b[k]) for k in served_a}
    return out


def operating_point_cis(policy: Policy, test: SplitOutcomes, alpha: float = UTILITY_ALPHA) -> OperatingPoint:
    """F1 and U_call differences to Always RAG at a policy's operating point, with paired CIs."""
    utility = policy.served - alpha * policy.decisions
    return {
        "tau": policy.tau,
        **policy.metrics(alpha),
        "dF1_vs_RAG": paired_ci(policy.served - test.rag),
        "dU_call_vs_RAG": paired_ci(utility - (test.rag - alpha)),
    }
