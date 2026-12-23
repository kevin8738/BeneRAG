"""Baseline policies of the canonical comparison, evaluated from their stored outputs (Tables D.1, D.2; Figure 3).

Each loader reads one baseline's stored per-question scores (and, for Self-RAG, its own answers) aligned to the
canonical validation / test order of the router frame; ``evaluate_baselines`` applies the registered decision rules.
Baselines without stored outputs are skipped. ``fixed_policies`` gives Always LLM and Always RAG and
``reference_policy`` a router at its validation-selected threshold (Appendix C.2).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.baselines import info_need
from benerag.baselines.evaluation import BaselineResult, evaluate_rule, per_question_f1
from benerag.baselines.registry import decision_rule
from benerag.baselines.selfrag import own_answer_outcomes
from benerag.io import ScoreSource, read_records, read_table, records_field
from benerag.policy import invoke, select_threshold

SCORE_COLUMN = "score"


@dataclass(frozen=True)
class BaselineInputs:
    """Locations of stored baseline outputs (leave a field empty to skip that baseline)."""

    seakr: Sequence[Path] = ()
    rowen: Sequence[Path] = ()
    adaptive_rag: Path | None = None
    skr: Path | None = None
    self_rag: Sequence[Path] = ()
    merged_outputs: Path | None = None
    info_need: Path | None = None


@dataclass
class ScoreSet:
    """Per-question scores of one baseline (validation scores only for validation-selected thresholds)."""

    test: np.ndarray
    val: np.ndarray | None = None
    outcomes: Mapping[str, np.ndarray] | None = None
    extra: dict = field(default_factory=dict)


def stem_exists(stem: str | Path | None) -> bool:
    """Whether both score files ``<stem>_val.csv`` and ``<stem>_test.csv`` exist."""
    if stem is None:
        return False
    source = ScoreSource.from_stem(stem)
    return all(path is not None and path.exists() for path in (source.val, source.test))


def stem_scores(stem: str | Path, val: pd.DataFrame, test: pd.DataFrame, column: str = SCORE_COLUMN) -> ScoreSet:
    """Validation and test scores of a ``<stem>_{val,test}.csv`` pair, aligned to the frame order."""
    source = ScoreSource.from_stem(stem, column)
    return ScoreSet(test=source.load("test", test["qid"]), val=source.load("val", val["qid"]))


def _field_scores(paths: Sequence[Path], qids: Sequence[str], name: str) -> np.ndarray:
    return np.asarray(records_field(read_records(paths), qids, name), dtype=float)


def _seakr(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    return ScoreSet(_field_scores(inputs.seakr, test["qid"], "base_uncertainty")) if inputs.seakr else None


def _rowen(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    return ScoreSet(_field_scores(inputs.rowen, test["qid"], "z_cl")) if inputs.rowen else None


def _adaptive_rag(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    return stem_scores(inputs.adaptive_rag, val, test) if inputs.adaptive_rag else None


def _skr(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    return stem_scores(inputs.skr, val, test) if inputs.skr else None


def gold_answers(merged_outputs: Path, qids: Sequence[str]) -> list:
    """Gold-answer cells of the merged branch outputs for ``qids``."""
    gold = read_table(merged_outputs, columns=["qid", "gold_answers"], keep_default_na=False).set_index("qid")
    if not gold.index.is_unique:
        raise ValueError(f"{merged_outputs}: duplicate qids")
    missing = pd.Index(qids).difference(gold.index)
    if len(missing):
        raise ValueError(f"{merged_outputs}: missing gold rows for {len(missing)} qids")
    return gold.loc[list(qids), "gold_answers"].tolist()


def _self_rag(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    if not inputs.self_rag or inputs.merged_outputs is None:
        return None
    records = read_records(inputs.self_rag)
    qids = test["qid"].tolist()
    stored = np.asarray(records_field(records, qids, "did_retrieve"), dtype=bool)
    scores = np.asarray(records_field(records, qids, "retrieve_score"), dtype=float)
    outcomes = own_answer_outcomes(records_field(records, qids, "answer"), gold_answers(inputs.merged_outputs, qids))
    return ScoreSet(scores, outcomes=outcomes, extra={"stored_decisions": stored})


def info_need_raw(directory: Path, split: str, qids: Sequence[str], field_name: str) -> list:
    """Raw information-need outputs of one split (``gen_<split>.jsonl``), aligned to ``qids``."""
    return records_field(read_records([Path(directory) / f"gen_{split}.jsonl"]), qids, field_name)


def _info_need_probability(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    if inputs.info_need is None:
        return None
    return ScoreSet(info_need.probability_scores(info_need_raw(inputs.info_need, "test", test["qid"], "prob_raw")),
                    info_need.probability_scores(info_need_raw(inputs.info_need, "val", val["qid"], "prob_raw")))


def _info_need_yes_no(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame) -> ScoreSet | None:
    if inputs.info_need is None:
        return None
    raw = info_need_raw(inputs.info_need, "test", test["qid"], "yn_raw")
    return ScoreSet(info_need.yes_no_retrieve(raw).astype(float))


LOADERS: dict[str, Callable[[BaselineInputs, pd.DataFrame, pd.DataFrame], ScoreSet | None]] = {
    "self_rag": _self_rag,
    "seakr": _seakr,
    "rowen": _rowen,
    "adaptive_rag": _adaptive_rag,
    "skr": _skr,
    "info_need_probability": _info_need_probability,
    "info_need_yes_no": _info_need_yes_no,
}


def evaluate_baselines(inputs: BaselineInputs, val: pd.DataFrame, test: pd.DataFrame,
                       names: Sequence[str] = tuple(LOADERS)) -> dict[str, BaselineResult]:
    """Results of every baseline in ``names`` whose stored outputs are given."""
    results = {}
    for name in names:
        scores = LOADERS[name](inputs, val, test)
        if scores is None:
            continue
        result = evaluate_rule(name, decision_rule(name), scores.test, test, scores.val, val, scores.outcomes)
        if "stored_decisions" in scores.extra:
            result.extra["stored_decisions_match"] = bool(np.array_equal(scores.extra["stored_decisions"],
                                                                         result.decisions))
        results[name] = result
    return results


def fixed_policies(test: pd.DataFrame) -> dict[str, BaselineResult]:
    """The fixed policies of Appendix D.3: Always LLM (RR 0) and Always RAG (RR 1)."""
    out = {}
    for name, value in (("always_llm", False), ("always_rag", True)):
        use = np.full(len(test), value, dtype=bool)
        out[name] = BaselineResult(name, None, use, per_question_f1(use, test))
    return out


def reference_policy(name: str, val_scores: np.ndarray, test_scores: np.ndarray, val: pd.DataFrame,
                     test: pd.DataFrame, tau: float | None = None) -> BaselineResult:
    """A router policy at its validation-selected threshold (Appendix C.2, grid 0.02..0.94) or at a given ``tau``."""
    if tau is None:
        tau = select_threshold(val_scores, val["llm_f1"], val["rag_f1"], rule="grid")
    use = invoke(test_scores, tau)
    return BaselineResult(name, float(tau), use, per_question_f1(use, test))
