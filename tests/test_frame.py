import numpy as np
import pandas as pd
import pytest

from benerag.router.frame import (
    check_split_sizes,
    csv_roundtrip_floats,
    document_disjoint_split,
    rescore_retrieval_branch,
    split_frame,
)

FRAME = pd.DataFrame(
    {
        "qid": ["a", "b", "c"],
        "split": ["train", "val", "test"],
        "llm_f1": [0.0, 1.0, 0.5],
        "rag_f1": [0.0, 0.0, 0.5],
        "rag_em": [0.0, 0.0, 0.0],
        "y_benefit": [0, 0, 0],
        "text": ["t1", "t2", "t3"],
    }
)


def test_rescore_retrieval_branch_replaces_only_the_retrieval_outcomes():
    out = rescore_retrieval_branch(
        FRAME, {"a": "Paris", "b": "x", "c": "Rome"}, {"a": "['Paris']", "b": "['y']", "c": "['Rome']"}
    )
    assert out["rag_f1"].tolist() == [1.0, 0.0, 1.0]
    assert out["rag_em"].tolist() == [1.0, 0.0, 1.0]
    assert out["y_benefit"].tolist() == [1, 0, 1]
    assert out["text"].tolist() == FRAME["text"].tolist()
    with pytest.raises(ValueError):
        rescore_retrieval_branch(FRAME, {"a": "Paris"}, {"a": "['Paris']"})


def test_csv_roundtrip_is_idempotent():
    x = np.array([2 / 3, 0.1 + 0.2, 1.0])
    once = csv_roundtrip_floats(x)
    assert np.array_equal(once, csv_roundtrip_floats(once))


def test_document_disjoint_split_keeps_documents_together():
    docs = pd.Series([f"d{i // 3}" for i in range(300)])
    out = document_disjoint_split(pd.Series([f"q{i}" for i in range(300)]), docs)
    per_doc = out.assign(doc=docs).groupby("doc")["split"].nunique()
    assert (per_doc == 1).all()
    assert out["split"].value_counts().to_dict() == {"train": 240, "val": 30, "test": 30}


def test_split_frame_and_size_check():
    parts = split_frame(FRAME)
    assert [len(parts[s]) for s in ("train", "val", "test")] == [1, 1, 1]
    assert parts["val"].index.tolist() == [0]
    with pytest.raises(ValueError):
        check_split_sizes(FRAME)
    check_split_sizes(FRAME, {"train": 1, "val": 1, "test": 1})
