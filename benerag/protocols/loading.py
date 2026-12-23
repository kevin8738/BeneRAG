"""Readers shared by the protocol scripts (Appendices B.2, G.4, H.3-H.5 and H.8).

Frame outcomes, gold answers, the sources of the pool-context builders and the frozen canonical thresholds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from benerag.io import ScoreSource
from benerag.protocols.evaluation import SplitOutcomes, threshold_on
from benerag.router.frame import read_split, split_frame

OUTCOME_COLUMNS = ["qid", "dataset", "split", "llm_f1", "rag_f1", "y_benefit"]


def read_frame(path: str | Path) -> pd.DataFrame:
    """Outcome columns of a router frame (qid as string)."""
    frame = pd.read_parquet(path, columns=OUTCOME_COLUMNS)
    frame["qid"] = frame["qid"].astype(str)
    return frame


def frame_outcomes(path: str | Path) -> dict[str, SplitOutcomes]:
    """Validation and test outcomes of a router frame."""
    parts = split_frame(read_frame(path))
    return {name: SplitOutcomes.from_frame(parts[name]) for name in ("val", "test")}


def read_gold(corpus_path: str | Path) -> dict[str, object]:
    """``qid -> gold_answers`` cell of the base corpus (default missing-value parsing, as at generation time)."""
    corpus = pd.read_csv(corpus_path, usecols=pd.Index(["qid", "gold_answers"]))
    return dict(zip(corpus["qid"].astype(str), corpus["gold_answers"], strict=True))


def read_pool_source(path: str | Path, split_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test questions in table order and the full document table of the pool-context builders."""
    corpus = pd.read_csv(
        path, keep_default_na=False, usecols=pd.Index(["qid", "dataset", "question", "source_document"])
    )
    corpus["qid"] = corpus["qid"].astype(str)
    split = read_split(split_path)
    test = corpus[corpus["qid"].map(split) == "test"].reset_index(drop=True)
    return test, corpus


def read_titles(path: str | Path) -> dict[str, list[str]]:
    """``qid -> supporting titles`` JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frozen_thresholds(sources: Mapping[str, ScoreSource], canonical_val: SplitOutcomes) -> dict[str, float]:
    """Each router's tau selected on the canonical validation frame (Appendix C.2), kept fixed under a protocol."""
    return {
        name: threshold_on(source.load("val", canonical_val.qids), canonical_val) for name, source in sources.items()
    }
