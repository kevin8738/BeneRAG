"""Retrained BeneRAG variants at their own validation thresholds (Tables 11, 13 and 14; Appendices E.2, F.1, G.1-G.2).

Each variant is evaluated at the tau that the threshold rule of Appendix C.2 selects on its own validation scores:
  input ablation      Table 11: question only, sampled answers only, question + samples, full input
  sample count        Table 13: K = 1 / 3 / 5 no-retrieval samples, each on the frame built with that K
  benefit margin      Table 14: eps = 0.02 / 0.05 / 0.10 / 0.15 (AUROC against the canonical eps = 0.05 label)
  document-disjoint   Appendix E.2: the document-disjoint 8:1:1 split (threshold on its validation part)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from benerag.io import ScoreRegistry
from benerag.metrics import UTILITY_ALPHA, benefit_auroc, policy_metrics, u_call
from benerag.paths import run_stem
from benerag.policy import select_threshold
from benerag.router.frame import load_split

# Test labels that can change between the extreme margins of Table 14 (the 143 examples of Appendix G.2).
EPS_CHANGE_RANGE = (0.02, 0.15)


@dataclass(frozen=True)
class Variant:
    """One retrained run: its label, run stem and the frame (key into the frame paths) it is evaluated on."""

    label: str
    stem: str
    frame: str = "canonical"


def own_threshold_row(
    val_scores: np.ndarray, test_scores: np.ndarray, val: pd.DataFrame, test: pd.DataFrame
) -> dict[str, float]:
    """Validation tau (Appendix C.2), the test operating point at that tau and the test benefit AUROC."""
    tau = select_threshold(val_scores, val["llm_f1"], val["rag_f1"])
    test_point = policy_metrics(test_scores > tau, test)
    row = {"tau": tau, **{k: test_point[k] for k in ("F1", "EM", "RR", "U_call")}}
    row["AUROC"] = benefit_auroc(test["y_benefit"], test_scores)
    return row


def always_rag_row(test: pd.DataFrame, alpha: float = UTILITY_ALPHA) -> dict[str, float]:
    """Always RAG on the evaluated test rows (F1, RR 1, U_call)."""
    rag = float(test["rag_f1"].mean())
    return {"F1": rag, "RR": 1.0, "U_call": u_call(rag, 1.0, alpha)}


INPUT_ABLATION = (
    Variant("question", run_stem("benerag", tag="txt-question")),
    Variant("samples", run_stem("benerag", tag="txt-samples")),
    Variant("question + samples", run_stem("benerag", tag="txt-qs")),
    Variant("full", run_stem("benerag")),
)
SAMPLE_COUNT = (
    Variant("K=1", run_stem("benerag", tag="k1"), "k1"),
    Variant("K=3", run_stem("benerag"), "canonical"),
    Variant("K=5", run_stem("benerag", tag="k5"), "k5"),
)
BENEFIT_MARGIN = (
    Variant("eps 0.02", run_stem("benerag", tag="eps0.02")),
    Variant("eps 0.05", run_stem("benerag")),
    Variant("eps 0.10", run_stem("benerag", tag="eps0.10")),
    Variant("eps 0.15", run_stem("benerag", tag="eps0.15")),
)
DOCUMENT_DISJOINT = (Variant("BeneRAG document-disjoint", run_stem("benerag", tag="docsplit")),)


@dataclass
class VariantContext:
    """Score registry, frame paths by key and the optional split map of the variants."""

    registry: ScoreRegistry
    frames: Mapping[str, str | Path]
    split_map: str | Path | None = None

    def splits(self, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        path = self.frames[key]
        return load_split(path, "val", split_map=self.split_map), load_split(path, "test", split_map=self.split_map)

    def row(self, variant: Variant) -> dict[str, float]:
        val, test = self.splits(variant.frame)
        return own_threshold_row(
            self.registry.scores(variant.stem, "val", val["qid"]),
            self.registry.scores(variant.stem, "test", test["qid"]),
            val,
            test,
        )


VariantTable = TypedDict(
    "VariantTable",
    {
        "rows": dict[str, dict[str, float]],
        "test_labels_changeable_0.02_to_0.15": NotRequired[int],
        "n_test": NotRequired[int],
    },
)


def input_ablation(ctx: VariantContext) -> VariantTable:
    """Table 11 rows (Appendix F.1); the question-only row is also the Weighted Q-B row of Table D.1."""
    return {"rows": {v.label: ctx.row(v) for v in INPUT_ABLATION}}


def sample_count(ctx: VariantContext) -> VariantTable:
    """Table 13 rows (Appendix G.1); their RR also feed the token accounting of Table 15."""
    return {"rows": {v.label: ctx.row(v) for v in SAMPLE_COUNT}}


def benefit_margin(ctx: VariantContext) -> VariantTable:
    """Table 14 rows (Appendix G.2) and the number of test labels that the margin range can change."""
    test = ctx.splits("canonical")[1]
    margin = (test["rag_f1"] - test["llm_f1"]).to_numpy()
    low, high = EPS_CHANGE_RANGE
    return {
        "rows": {v.label: ctx.row(v) for v in BENEFIT_MARGIN},
        "test_labels_changeable_0.02_to_0.15": int(((margin > low) & (margin <= high)).sum()),
    }


def document_disjoint(ctx: VariantContext) -> VariantTable:
    """Appendix E.2: Always RAG and BeneRAG on the document-disjoint evaluation partition and its size."""
    test = ctx.splits("canonical")[1]
    rows = {"Always RAG": always_rag_row(test), **{v.label: ctx.row(v) for v in DOCUMENT_DISJOINT}}
    return {"rows": rows, "n_test": len(test)}


TABLES: dict[str, Callable[[VariantContext], VariantTable]] = {
    "input_ablation": input_ablation,
    "sample_count": sample_count,
    "benefit_margin": benefit_margin,
    "document_disjoint": document_disjoint,
}
