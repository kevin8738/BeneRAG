"""Source corpus and canonical split (Section 4.1; Appendix A.3; Table 5).

The source corpus is the question table of SQuAD v1.1, HotpotQA (distractor setting) and AdversarialQA built from
Hugging Face by ``benerag.data.source_datasets``: 229,021 questions with ``qid``, ``dataset``, ``question``,
``gold_answers`` (Python repr of the reference aliases) and ``source_document``, in corpus order. Every step reads it
with ``read_source_questions`` and selects the rows of a split with the qid lists in ``splits/``.

The canonical split of Appendix A.3 is stratified by the Qwen2.5 benefit labels: a stratified 80:20 train/test split, a
stratified 80:20 train/val split of the training part and a stratified 10,000-question sample of the test part (all
seed 42), giving 146,572 / 36,644 / 10,000 questions. ``stratified_split`` is that draw; the resulting qid list is
``splits/canonical_split.csv`` and is what every step reads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from benerag.data.source_datasets import SOURCE_COLUMNS
from benerag.router.frame import SOURCE_DATASETS

SPLIT_SEED = 42
TEST_FRACTION = 0.2
VAL_FRACTION = 0.2
TEST_SIZE = 10_000
SPLIT_ORDER = ("train", "val", "test")
POOL_COLUMNS = ("qid", "dataset", "question", "source_document")


def read_source_questions(path: str | Path, columns: Sequence[str] = SOURCE_COLUMNS) -> pd.DataFrame:
    """Columns of the source question table in corpus order, every cell read verbatim as a string."""
    names = pd.Index(columns)
    frame = pd.read_csv(path, usecols=names, keep_default_na=False, dtype=str)
    return frame[names]


def split_rows(corpus: pd.DataFrame, split: Mapping[str, str]) -> pd.DataFrame:
    """Corpus rows of the questions in ``split`` (qid -> split name), in corpus order, with a ``split`` column."""
    rows = corpus[corpus["qid"].isin(split.keys())].reset_index(drop=True)
    if not rows["qid"].is_unique or len(rows) != len(split):
        raise ValueError("the corpus does not cover the split exactly once")
    return rows.assign(split=rows["qid"].map(split))


def source_inputs(corpus: pd.DataFrame, split: Mapping[str, str], contexts: Mapping[str, str]) -> pd.DataFrame:
    """Source-generator inputs (Appendix A.1): the canonical-split questions in corpus order with their 1:5 context.

    The three generation jobs read this one table, so the 2,500-row generation chunks (seeded ``42 + chunk``) hold the
    same questions for every job.
    """
    rows = split_rows(corpus, split)
    missing = [q for q in rows["qid"] if q not in contexts]
    if missing:
        raise ValueError(f"{len(missing)} split questions have no context")
    return rows.assign(context=[contexts[q] for q in rows["qid"]])[["qid", "dataset", "question", "context"]]


def read_split_labels(path: str | Path) -> pd.DataFrame:
    """``qid`` and the binary benefit label ``y_benefit`` that stratifies the canonical split, in corpus order."""
    names = pd.Index(["qid", "y_benefit"])
    frame = pd.read_csv(path, usecols=names, dtype={"qid": str})
    return frame[names]


def stratified_split(
    labels: pd.DataFrame, seed: int = SPLIT_SEED, label: str = "y_benefit", test_size: int = TEST_SIZE
) -> pd.DataFrame:
    """Canonical split of Appendix A.3: membership (``qid``, ``split``) sorted by qid.

    ``labels`` holds every corpus question in corpus order. 80:20 train/test and then 80:20 train/val, both stratified
    on ``label``; the test part is reduced to a stratified sample of ``test_size`` questions, and questions outside
    that sample belong to no split.
    """
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(labels, test_size=TEST_FRACTION, random_state=seed, stratify=labels[label])
    train, val = train_test_split(train, test_size=VAL_FRACTION, random_state=seed, stratify=train[label])
    if len(test) > test_size:
        _, test = train_test_split(test, test_size=test_size, random_state=seed, stratify=test[label])
    rows = [(q, name) for name, part in zip(SPLIT_ORDER, (train, val, test), strict=True) for q in part["qid"]]
    return pd.DataFrame(sorted(rows), columns=pd.Index(["qid", "split"]))


def write_split(path: str | Path, split: pd.DataFrame) -> Path:
    """Write a ``qid, split`` list as the committed split files are stored (UTF-8, ``\\n`` line ends)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    split[["qid", "split"]].to_csv(path, index=False, lineterminator="\n")
    return path


def dataset_composition(frame: pd.DataFrame, datasets: Sequence[str] = SOURCE_DATASETS) -> pd.DataFrame:
    """Table 5: questions and positive-benefit rate P(z_ben = 1) per dataset of the canonical test set, plus the
    pooled row."""
    test = frame[frame["split"] == "test"]
    rows = []
    for name in (*datasets, "pooled"):
        group = test if name == "pooled" else test[test["dataset"] == name]
        rows.append({"dataset": name, "n": int(len(group)), "positive_benefit_rate": float(group["y_benefit"].mean())})
    return pd.DataFrame(rows)
