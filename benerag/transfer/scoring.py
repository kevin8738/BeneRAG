"""Frozen-router scores on target texts and the score files the transfer analyses read (Table 4; Appendix H.1-H.7).

Text routers score each target's own router texts: BeneRAG and the common F-C router on the generator-transfer
targets (Tables 4, 17, 18, H.1; Appendix I reads the same two columns). Question-only routers (Q-B, weighted Q-B)
read only the ``Question:`` line, which is the same string on every target, so their source test scores apply to
every target unchanged and are not scored here.

Score file layout: ``qid`` followed by one float64 column per router, in the canonical test order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.io import read_table, write_table
from benerag.paths import run_stem
from benerag.router import REFERENCE_SEED
from benerag.router.score import SCORE_BATCH, score_checkpoint

TARGET_ROUTERS = ("benerag", "fc")


def target_column(seed: int) -> str:
    """Score-file column of a seed's router."""
    return "benerag" if seed == REFERENCE_SEED else run_stem("benerag", seed)


def score_texts(
    checkpoint: str | Path, texts: Sequence[str], device: str = "cpu", batch_size: int = SCORE_BATCH
) -> np.ndarray:
    """Sigmoid scores b(q) (Eq. (5)) of a saved router checkpoint on the given texts, as float64."""
    return score_checkpoint(checkpoint, list(texts), device=device, batch_size=batch_size).astype(np.float64)


def write_score_file(
    path: str | Path, qids: Sequence[str], columns: Mapping[str, Sequence[float] | np.ndarray]
) -> Path:
    """Write ``qid`` and one float64 column per router, merging into an existing file with the same qids."""
    path = Path(path)
    table = pd.DataFrame({"qid": [str(q) for q in qids]})
    if path.exists():
        current = read_table(path)
        if current["qid"].tolist() != table["qid"].tolist():
            raise ValueError(f"{path} exists with a different qid order")
        table = current
    for name, values in columns.items():
        scores = np.asarray(values, dtype=np.float64)
        if scores.shape != (len(table),):
            raise ValueError(f"{name}: expected one score per question ({len(table)},), got {scores.shape}")
        table[name] = scores
    return write_table(path, table)


def read_score_column(path: str | Path, column: str, qids: Sequence[str]) -> np.ndarray:
    """One router column of a score file, aligned to ``qids``."""
    table = read_table(path, columns=["qid", column]).set_index("qid")[column]
    values = table.reindex([str(q) for q in qids])
    if values.isna().any():
        raise ValueError(f"{path}: column {column!r} misses {int(values.isna().sum())} qids")
    return values.to_numpy(np.float64)
