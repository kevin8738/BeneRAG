"""Training-free trigger scores (Appendix D.2), the Table 8 outcome oracle and the evaluation scripts' input options.

Router score files and run stems are resolved by ``benerag.io.ScoreRegistry`` and ``benerag.paths.run_stem``; frame
splits are read with ``benerag.router.frame.load_split``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.io import ScoreRegistry
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    merged_branch_outputs_path,
    run_stem,
    score_file,
    scores_dir,
)

TRIGGER_COLUMNS = ["n_unique_answers", "self_confidence_score"]


def _agreement(frame: pd.DataFrame) -> np.ndarray:
    return frame["n_unique_answers"].to_numpy(float)


def _confidence(frame: pd.DataFrame) -> np.ndarray:
    return -frame["self_confidence_score"].to_numpy(float)


def _oracle(frame: pd.DataFrame) -> np.ndarray:
    return (frame["rag_f1"] - frame["llm_f1"]).to_numpy(float)


TRIGGERS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "agreement": _agreement,
    "confidence": _confidence,
    "oracle": _oracle,
}


def trigger_scores(name: str, frame: pd.DataFrame) -> np.ndarray:
    """Training-free scores (Appendix D.2), higher favoring retrieval: agreement = number of distinct normalized
    samples, confidence = negated verbalized confidence; oracle = the realized benefit Delta_S (outcome oracle of
    Table 8)."""
    return TRIGGERS[name](frame)


def add_input_arguments(parser: argparse.ArgumentParser, frame: bool = True) -> None:
    """The input options shared by the evaluation scripts."""
    if frame:
        parser.add_argument("--frame", default=str(canonical_frame_path()), help="router frame (parquet)")
    parser.add_argument("--scores-dir", default=str(scores_dir()), help="directory of <stem>_{val,test}.csv")
    parser.add_argument("--score-map", default=None, help="JSON mapping run stems to other score files")


def registry_from_args(args: argparse.Namespace) -> ScoreRegistry:
    """Score registry built from ``--scores-dir`` and ``--score-map``."""
    return ScoreRegistry.from_map(args.score_map, args.scores_dir)


def add_error_arguments(parser: argparse.ArgumentParser) -> None:
    """Inputs shared by the frozen source-router analyses in Appendix I."""
    parser.add_argument("--branch-outputs", type=Path, default=merged_branch_outputs_path())
    parser.add_argument("--frame", type=Path, default=canonical_frame_path())
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    stem = run_stem("benerag")
    parser.add_argument("--scores", type=Path, default=score_file(stem, "test"))
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--tau", type=float, help="router threshold (default: the paper rule on --val-scores)")
    parser.add_argument("--val-scores", type=Path, default=score_file(stem, "val"))
