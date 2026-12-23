"""Frozen, threshold-recalibrated and retrained routers on a protocol frame (Tables 3, 21, H.4 and H.5).

Used for the distractor-free protocol (Table 21, Appendix H.5), the shared SQuAD corpus (Table 3, Appendices G.4 and
H.3) and BGE-mined pools (Tables H.4 and H.5, Appendix H.8). Every table has the frozen canonical BeneRAG router;
``ADAPTATION_CONFIGS`` lists, per protocol, whether its threshold is also recalibrated, the canonical routers whose
threshold is re-chosen on the protocol's validation labels (common F-C), the routers retrained on the protocol
frame, the paired comparisons, the exact-budget rows and comparisons, the frozen-at-retrained-rate rows and the
operating points whose F1 / U_call gaps to Always RAG are reported with intervals.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict

import pandas as pd

from benerag.protocols.evaluation import (
    Differences,
    OperatingPoint,
    PolicyRow,
    RouterSet,
    SplitOutcomes,
    budget_differences,
    budget_f1,
    fixed_rows,
    operating_point_cis,
    pair_differences,
    paired_ci,
    policy_row,
    protocol_policies,
    rate_matched_policies,
)
from benerag.router.frame import split_frame

# Row name -> estimator of experiments/router/train_router.py.
ESTIMATORS = {"BeneRAG": "benerag", "F-B": "fb", "F-C": "fc", "Q-B": "qb"}
FROZEN = ("BeneRAG",)


@dataclass(frozen=True)
class AdaptationConfig:
    """What one protocol table reports."""

    retrained: tuple[str, ...]
    recalibrated: bool
    operating_points: tuple[str, ...]
    common: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()
    budgets: tuple[str, ...] = ()
    budget_pairs: tuple[tuple[str, str], ...] = ()
    rate_matched: Mapping[str, str] = field(default_factory=dict)


ADAPTATION_CONFIGS: dict[str, AdaptationConfig] = {
    # Table 21, Appendix H.5 text and the Section 4.4 distractor-free sentence.
    "clean": AdaptationConfig(
        retrained=("BeneRAG",), recalibrated=True, operating_points=("BeneRAG recalibrated", "BeneRAG retrained")
    ),
    # Table 3, Appendix H.3, the seed-42 paragraph of Appendix G.4 and the Section 4.4 shared-corpus paragraphs.
    "shared_corpus": AdaptationConfig(
        retrained=("BeneRAG", "F-B", "Q-B", "F-C"),
        recalibrated=True,
        operating_points=("BeneRAG retrained",),
        pairs=(("BeneRAG retrained", "F-C retrained"),),
    ),
    # Tables H.4 and H.5, Appendix H.8 text and the Section 4.4 BGE paragraph.
    "bge_pool": AdaptationConfig(
        retrained=("BeneRAG",),
        recalibrated=False,
        common=("F-C",),
        operating_points=("BeneRAG frozen", "BeneRAG retrained"),
        pairs=(("BeneRAG retrained", "common F-C"),),
        budgets=("common F-C", "BeneRAG frozen", "BeneRAG retrained"),
        budget_pairs=(("BeneRAG retrained", "common F-C"),),
        rate_matched={"BeneRAG": "BeneRAG"},
    ),
}


class AdaptationResult(TypedDict):
    n_val: int
    n_test: int
    rows: list[PolicyRow]
    budgets: dict[str, dict[str, float]]
    pairs: Differences
    budget_differences: Differences
    operating_points: dict[str, OperatingPoint]
    protocol: NotRequired[str]
    canonical_taus: NotRequired[dict[str, float]]


def evaluate_adaptation(frame: pd.DataFrame, routers: RouterSet, config: AdaptationConfig) -> AdaptationResult:
    """All rows, budgets, comparisons and operating-point intervals of one protocol frame."""
    parts = split_frame(frame)
    val, test = SplitOutcomes.from_frame(parts["val"]), SplitOutcomes.from_frame(parts["test"])
    policies = protocol_policies(val, test, routers, config.recalibrated)
    matched = rate_matched_policies(policies, config.rate_matched, test)
    rows = fixed_rows(test) + [policy_row(p, test) for p in policies.values()]
    for label, (retrained, policy) in matched.items():
        rows.append(
            {
                "row": label,
                "kind": policy.kind,
                **policy.metrics(),
                "retrained_minus_this": paired_ci(policies[retrained].served - policy.served),
            }
        )
    return {
        "n_val": len(val.qids),
        "n_test": len(test.qids),
        "rows": rows,
        "budgets": budget_f1({k: policies[k] for k in config.budgets if k in policies}, test),
        "pairs": pair_differences(policies, config.pairs),
        "budget_differences": budget_differences(policies, config.budget_pairs, test),
        "operating_points": {
            label: operating_point_cis(policies[label], test) for label in config.operating_points if label in policies
        },
    }
