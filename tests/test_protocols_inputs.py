import json

import pandas as pd
import pytest

from benerag.protocols.inputs import (
    ContextSources,
    chunk_rows,
    clean_context,
    inputs_for_contexts,
    n_chunks,
    protocol_inputs,
)
from benerag.protocols.registry import RetrievalProtocol


def corpus():
    return pd.DataFrame(
        {
            "qid": ["a", "b", "c"],
            "dataset": ["d1", "d1", "d2"],
            "question": ["qa", 1.5, "qc"],
            "gold_answers": ["['x']"] * 3,
            "source_document": ["Doc a.", "Doc b.", "Doc c."],
            "split": ["train", "val", "test"],
        }
    )


def test_clean_context_is_the_own_document_top3():
    pytest.importorskip("rank_bm25")
    document = "Rome is in Italy. Paris is in France.\n\nBerlin is in Germany."
    assert (
        clean_context(document, "where is rome") == "Rome is in Italy.\n\nParis is in France.\n\nBerlin is in Germany."
    )
    assert clean_context("x" * 800, "x") == "x" * 420 + "\n\n" + "x" * 278
    assert clean_context("", "q") == ""


def test_inputs_keep_corpus_order_and_config_keys():
    table = inputs_for_contexts(corpus(), {"c": "C", "a": "A"}, config="k1")
    assert table["qid"].tolist() == ["a", "c"]
    assert table["key"].tolist() == ["k1:a", "k1:c"] and table["config"].tolist() == ["k1", "k1"]
    with pytest.raises(ValueError):
        inputs_for_contexts(corpus(), {"zzz": "?"})
    assert inputs_for_contexts(corpus(), {"b": "B"})["question"].tolist() == ["1.5"]


def test_protocol_inputs_from_jsonl(tmp_path):
    for name, rows in {"p1": [("a", "A1"), ("b", "B1")], "p2": [("a", "A2"), ("b", "B2")]}.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps({"qid": q, "context": c}) + "\n" for q, c in rows), encoding="utf-8"
        )
    protocol = RetrievalProtocol(
        name="toy",
        description="",
        context="jsonl",
        n_questions=4,
        retrainable=False,
        reference_batch_size=8,
        context_files=("p1", "p2"),
        configs=("x", "y"),
    )
    sources = ContextSources(corpus=corpus(), context_path=lambda n: tmp_path / f"{n}.jsonl")
    table = protocol_inputs(protocol, sources)
    assert table["key"].tolist() == ["x:a", "x:b", "y:a", "y:b"]
    assert table["context"].tolist() == ["A1", "B1", "A2", "B2"]


def test_chunking():
    assert n_chunks(5000) == 2 and n_chunks(5001) == 3
    frame = pd.DataFrame({"key": range(7)})
    assert chunk_rows(frame, 1, chunk_rows=3)["key"].tolist() == [3, 4, 5]
