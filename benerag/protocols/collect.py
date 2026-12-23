"""Protocol answers merged, scored and turned into a protocol router frame (Appendices H.3, H.5 and H.8).

A protocol frame is the canonical router frame (same router text, no-retrieval outcomes and features) with only the
retrieval branch replaced: ``rag_f1`` / ``rag_em`` are the protocol answers scored with token F1 / EM (Eq. (8))
against the gold aliases and ``y_benefit`` is recomputed (Eqs. (2)-(3)). Recalibrated and retrained routers of
Tables 3, 21 and H.4 use these labels. For the shared-corpus protocol the frame keeps only the questions that have a
protocol answer (the SQuAD questions of the shared index).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.io import iter_jsonl, read_json, sha256_file
from benerag.protocols.inputs import chunk_rows, n_chunks
from benerag.router.frame import csv_roundtrip_floats, rescore_retrieval_branch
from benerag.text import parse_gold_answers, token_f1


def chunk_answers(parts_dir: Path, chunk: int, expected_keys: set[str]) -> list[dict]:
    """Answers of one finished chunk, checked against its done marker and the expected input keys."""
    markers = sorted(Path(parts_dir).glob(f"done_c{chunk:03d}_*.json"))
    if len(markers) != 1:
        raise ValueError(f"chunk {chunk}: {len(markers)} done markers (need exactly one)")
    marker = read_json(markers[0])
    part = Path(parts_dir) / f"rag_c{chunk:03d}_{marker['worker']}.jsonl"
    if sha256_file(part) != marker["sha256"]:
        raise ValueError(f"{part.name}: content differs from its done marker")
    records = list(iter_jsonl(part))
    keys = [r["key"] for r in records]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError(f"chunk {chunk}: incomplete or duplicate answers")
    return records


def merge_answers(inputs: pd.DataFrame, parts_dir: Path) -> pd.DataFrame:
    """One answer per input row, in input order (all chunks must be finished)."""
    by_key: dict[str, dict] = {}
    for chunk in range(n_chunks(len(inputs))):
        expected = set(chunk_rows(inputs, chunk)["key"])
        by_key.update({r["key"]: r for r in chunk_answers(parts_dir, chunk, expected)})
    answers = inputs[["key", "qid", "split", "dataset"]].copy()
    if "config" in inputs:
        answers.insert(2, "config", inputs["config"].to_numpy())
    answers["answer"] = [by_key[k]["answer"] for k in inputs["key"]]
    answers["hit_max_new_tokens"] = [bool(by_key[k]["hit_max_new_tokens"]) for k in inputs["key"]]
    return answers


def score_answers(answers: list[str], qids: list[str], gold_answers: Mapping[str, object]) -> np.ndarray:
    """Token F1 (Eq. (8)) of answers against the gold aliases (values as read back from a CSV)."""
    gold = [parse_gold_answers(gold_answers[q]) for q in qids]
    f1 = np.array([float(token_f1(a, g)) for a, g in zip(answers, gold, strict=True)])
    return csv_roundtrip_floats(f1)


def answer_scores(answers: pd.DataFrame, gold_answers: Mapping[str, object], config: str | None = None
                  ) -> dict[str, float]:
    """``qid -> rag F1`` of the merged answers (of one configuration when the protocol has several)."""
    rows = answers if config is None else answers[answers["config"] == config]
    f1 = score_answers(rows["answer"].tolist(), rows["qid"].tolist(), gold_answers)
    return dict(zip(rows["qid"], f1, strict=True))


def protocol_frame(base_frame: pd.DataFrame, answers: pd.DataFrame, gold_answers: Mapping[str, object]
                   ) -> pd.DataFrame:
    """Canonical frame rows with protocol answers, retrieval branch rescored, column dtypes kept."""
    keep = base_frame[base_frame["qid"].isin(set(answers["qid"]))].reset_index(drop=True)
    if len(keep) != len(answers):
        raise ValueError(f"{len(answers)} answers but {len(keep)} matching frame rows")
    frame = rescore_retrieval_branch(keep, dict(zip(answers["qid"], answers["answer"], strict=True)), gold_answers)
    for column in ("rag_f1", "rag_em", "y_benefit"):
        frame[column] = frame[column].astype(keep[column].dtype)
    return frame
