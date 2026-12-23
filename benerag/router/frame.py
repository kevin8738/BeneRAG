"""Router frame: one row per question with O(q), y_0, y_1 and z_ben (Sections 3.1-3.2, Eqs. (1)-(4)).

Input is the merged branch-output table of the source generator (one row per question) with the columns in
``MERGED_COLUMNS``: ``llm_answers`` is a JSON list of the sampled no-retrieval answers, ``gold_answers`` the string
repr of the reference aliases, ``rag_f1`` / ``rag_em`` the scored retrieval answer a_1(q). Only the first K = 3 of the
cached samples are used (Appendix A.1): their normalized majority answer a_0(q) gives ``llm_f1`` / ``llm_em`` and
they are the samples serialized in the router text and summarized by the trigger features
(``benerag.router.features``). Rows keep the order of the merged table; the split comes from the canonical split file
(146,572 / 36,644 / 10,000 questions, Section 4.1).
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from benerag.io import read_table
from benerag.labels import BENEFIT_EPS, correctness_label
from benerag.router.features import answer_features
from benerag.router.serialize import question_from_text, serialize_observation
from benerag.text import exact_match, majority_answer, parse_gold_answers, token_f1

MERGED_COLUMNS = [
    "qid",
    "dataset",
    "question",
    "llm_answers",
    "gold_answers",
    "self_confidence_score",
    "rag_f1",
    "rag_em",
]
CANONICAL_SPLIT_SIZES = {"train": 146_572, "val": 36_644, "test": 10_000}
K_SAMPLES = 3
SOURCE_DATASETS = ("squad_v1", "hotpot_qa", "adversarial_qa")
DATASET_LABELS = {"squad_v1": "SQuAD", "hotpot_qa": "HotpotQA", "adversarial_qa": "AdversarialQA"}
EVAL_COLUMNS = ["qid", "dataset", "split", "llm_f1", "rag_f1", "llm_em", "rag_em", "y_benefit"]


def read_split(path: str | Path) -> dict[str, str]:
    """qid -> split from a CSV with columns ``qid, split``."""
    table = pd.read_csv(path, dtype=str)
    if not table["qid"].is_unique:
        raise ValueError(f"{path}: duplicate qids in the split file")
    return dict(zip(table["qid"], table["split"], strict=True))


def canonical_qids(split_path: str | Path, split: str = "test") -> list[str]:
    """qids of one split in the order of the canonical split file."""
    return [qid for qid, part in read_split(split_path).items() if part == split]


def load_split(
    frame_path: str | Path, split: str, columns: Sequence[str] = EVAL_COLUMNS, split_map: str | Path | None = None
) -> pd.DataFrame:
    """Rows of one split of a router frame in frame order (``split_map`` replaces the frame's split column first)."""
    wanted = list(dict.fromkeys(["qid", "split", *columns]))
    if split_map is None:
        frame = pd.read_parquet(frame_path, columns=wanted, filters=[("split", "==", split)])
    else:
        frame = pd.read_parquet(frame_path, columns=wanted)
        frame["qid"] = frame["qid"].astype(str)
        mapping = pd.read_csv(split_map, dtype=str).set_index("qid")["split"]
        frame["split"] = frame["qid"].map(mapping).to_numpy()
        frame = frame[frame["split"].eq(split)]
    frame["qid"] = frame["qid"].astype(str)
    if not frame["qid"].is_unique or set(frame["split"].unique()) - {split}:
        raise ValueError(f"{frame_path}: split {split!r} rows are not unique or not all of that split")
    return frame.reset_index(drop=True)


def split_questions(merged_outputs: str | Path, split_path: str | Path, split: str) -> pd.DataFrame:
    """qid, dataset and question of one canonical split, in the file order of the merged branch outputs."""
    rows = read_table(merged_outputs, columns=["qid", "dataset", "question"], keep_default_na=False)
    membership = read_table(split_path, columns=["qid", "split"]).set_index("qid")["split"]
    part = rows.loc[rows["qid"].map(membership) == split, ["qid", "dataset", "question"]].reset_index(drop=True)
    if not part["qid"].is_unique:
        raise ValueError(f"duplicate qids in the {split} rows of {merged_outputs}")
    return part


def baseline_frame(frame: pd.DataFrame, eps: float = BENEFIT_EPS) -> pd.DataFrame:
    """Router frame plus the question text and the correctness target ``y_cor`` (Eq. (10)); input of the Adaptive-RAG
    and SKR adaptations (Appendix D.3).

    The stored benefit label is checked against rag_f1 - llm_f1 > eps on the training and validation rows.
    """
    out = frame.copy()
    out["qid"] = out["qid"].astype(str)
    margin = out["rag_f1"].to_numpy() - out["llm_f1"].to_numpy()
    labelled = out["split"].isin(["train", "val"]).to_numpy()
    if not np.array_equal((margin[labelled] > eps).astype(int), out["y_benefit"].to_numpy()[labelled]):
        raise ValueError("y_benefit differs from 1[rag_f1 - llm_f1 > eps] on train/val rows")
    out["question"] = question_from_text(out["text"])
    out["y_cor"] = correctness_label(out["llm_f1"].to_numpy())
    return out


def read_merged_branch_outputs(path: str | Path) -> pd.DataFrame:
    """The columns of the merged branch-output CSV that the frame needs (empty cells stay empty strings)."""
    return read_table(path, columns=MERGED_COLUMNS, keep_default_na=False)


def parse_confidence(value: str | float) -> float | None:
    """Verbalized confidence c_conf(q) as a float; an empty cell means no parsed confidence."""
    return float(value) if value != "" else None


class MergedRow(Protocol):
    """Columns read from a merged branch row after assigning its split."""

    qid: str
    dataset: str
    split: str
    question: str
    llm_answers: str
    self_confidence_score: str | float
    gold_answers: str
    rag_f1: str | float
    rag_em: str | float


def frame_record(row: MergedRow, k: int = K_SAMPLES, eps: float = BENEFIT_EPS) -> dict[str, object]:
    """One frame row from one merged row (an itertuples record with the ``MERGED_COLUMNS`` fields and ``split``):
    y_0 of a_0 (Eq. (1)), the serialized observation (Eq. (4)) and z_ben (Eq. (3))."""
    samples = json.loads(row.llm_answers)[:k]
    final = majority_answer(samples)
    confidence = parse_confidence(row.self_confidence_score)
    gold = parse_gold_answers(row.gold_answers)
    record: dict[str, object] = {"qid": row.qid}
    record.update(answer_features(samples, confidence))
    llm_f1 = float(token_f1(final, gold))
    rag_f1 = float(row.rag_f1)
    record.update(
        {
            "dataset": row.dataset,
            "split": row.split,
            "llm_f1": llm_f1,
            "llm_em": float(exact_match(final, gold)),
            "rag_f1": rag_f1,
            "rag_em": float(row.rag_em),
            "text": serialize_observation(row.question, samples, confidence),
        }
    )
    record["y_benefit"] = int(rag_f1 - llm_f1 > eps)
    return record


def build_router_frame(
    merged: pd.DataFrame, split: Mapping[str, str], k: int = K_SAMPLES, eps: float = BENEFIT_EPS
) -> pd.DataFrame:
    """Router frame over the merged rows that belong to the split, in merged-table order."""
    rows = merged.assign(split=merged["qid"].astype(str).map(split))
    rows = rows[rows["split"].notna()].reset_index(drop=True)
    return pd.DataFrame([frame_record(row, k, eps) for row in rows.itertuples(index=False)])


def csv_roundtrip_floats(values: np.ndarray) -> np.ndarray:
    """Values after a pandas CSV write / read round trip.

    The canonical frame reads ``rag_f1`` / ``rag_em`` back from the merged CSV, and pandas' float parser can move a
    value by one ulp; frames rescored in memory pass through this to stay bit-identical to CSV-built frames.
    """
    text = pd.DataFrame({"v": np.asarray(values, dtype=float)}).to_csv(index=False)
    return pd.read_csv(io.StringIO(text))["v"].to_numpy()


def rescore_retrieval_branch(
    frame: pd.DataFrame, rag_answers: Mapping[str, str], gold_answers: Mapping[str, object], eps: float = BENEFIT_EPS
) -> pd.DataFrame:
    """Copy of a frame whose retrieval branch is replaced by the answers of another retrieval protocol (Section 4.4,
    Appendices B.2 and H); the no-retrieval branch and the observation text are shared.

    ``rag_f1`` / ``rag_em`` are rescored against the parsed gold aliases (with the CSV float round trip) and
    ``y_benefit`` is recomputed; every other column, including the no-retrieval outcomes and the text, is kept.
    """
    qids = frame["qid"].astype(str)
    missing = [q for q in qids if q not in rag_answers]
    if missing:
        raise ValueError(f"retrieval answers miss {len(missing)} of {len(qids)} frame qids")
    golds = [parse_gold_answers(gold_answers[q]) for q in qids]
    answers = [rag_answers[q] for q in qids]
    out = frame.copy()
    out["rag_f1"] = csv_roundtrip_floats(np.array([float(token_f1(a, g)) for a, g in zip(answers, golds, strict=True)]))
    out["rag_em"] = csv_roundtrip_floats(
        np.array([float(exact_match(a, g)) for a, g in zip(answers, golds, strict=True)])
    )
    out["y_benefit"] = (out["rag_f1"] - out["llm_f1"] > eps).astype(int)
    return out


def document_disjoint_split(
    qids: pd.Series, source_documents: pd.Series, seed: int = 42, fractions: tuple[float, float] = (0.8, 0.9)
) -> pd.DataFrame:
    """Document-disjoint split of Appendix E.2: qid -> train / val / test with every source document in exactly one
    split (8:1:1 over documents).

    Documents are taken in first-occurrence order and permuted with ``default_rng(seed)``; the first 80% of the
    permuted documents are train, the next 10% val and the rest test.
    """
    docs = pd.Series(source_documents).drop_duplicates().tolist()
    order = np.random.default_rng(seed).permutation(len(docs))
    cut_train, cut_val = int(len(docs) * fractions[0]), int(len(docs) * fractions[1])
    role = {
        docs[d]: ("train" if rank < cut_train else "val" if rank < cut_val else "test") for rank, d in enumerate(order)
    }
    return pd.DataFrame(
        {"qid": pd.Series(qids).astype(str).to_numpy(), "split": pd.Series(source_documents).map(role).to_numpy()}
    )


def split_frame(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / val / test parts of a frame, each re-indexed from 0 in frame order."""
    return {name: frame[frame["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}


def check_split_sizes(frame: pd.DataFrame, expected: Mapping[str, int] = CANONICAL_SPLIT_SIZES) -> None:
    """Raise if the split sizes differ from the canonical 146,572 / 36,644 / 10,000 (Section 4.1, Appendix A.3)."""
    counts = frame["split"].value_counts().to_dict()
    if counts != dict(expected):
        raise ValueError(f"split sizes {counts} differ from {dict(expected)}")
