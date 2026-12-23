import numpy as np
import pandas as pd
import pytest

from benerag.data.chunking import ChunkingSpec, chunk_document
from benerag.data.distractors import dataset_pool
from benerag.protocols.pool_contexts import (
    POOL_CONTEXT_SPECS,
    PoolContextSpec,
    build_pool_contexts,
    drop_supporting_paragraph,
    supporting_paragraph_indices,
)


def test_chunk_document_keeps_paragraph_alignment():
    chunks, paragraphs = chunk_document("One. Two.\n\nThree", ChunkingSpec())
    assert chunks == ["One.", "Two.", "Three"]
    assert paragraphs == ["One. Two.", "One. Two.", "Three"]
    windows, _ = chunk_document("x" * 25, ChunkingSpec(window=10, stride=5))
    assert windows == ["x" * 10] * 4


def test_variant_specs_change_one_parameter():
    base = PoolContextSpec()
    assert (base.chunking.window, base.chunking.stride, base.distractor_ratio, base.top_k, base.max_chars) == (
        420,
        280,
        5,
        3,
        700,
    )
    assert POOL_CONTEXT_SPECS["hotpot_canonical"] == PoolContextSpec(dataset="hotpot_qa")
    assert POOL_CONTEXT_SPECS["ratio_1to2"].distractor_ratio == 2
    assert POOL_CONTEXT_SPECS["retrieval_sensitivity_w560"].chunking == ChunkingSpec(window=560, stride=380)
    assert POOL_CONTEXT_SPECS["partial_evidence"].drop_supporting_paragraph


def test_supporting_paragraph_drop():
    doc = "T1: alpha\n\nOther: x\n\nT2: beta"
    assert supporting_paragraph_indices(doc.split("\n\n"), ["T2", "T1", "T9"]) == [0, 2]
    one = drop_supporting_paragraph(doc, ["T2"], np.random.default_rng(0))
    assert one.dropped == 2 and one.edited == "T1: alpha\n\nOther: x"
    none = drop_supporting_paragraph(doc, ["T9"], np.random.default_rng(0))
    assert none.dropped is None and none.edited == doc
    two = drop_supporting_paragraph(doc, ["T1", "T2"], np.random.default_rng(42))
    expected = [0, 2][int(np.random.default_rng(42).integers(2))]
    assert two.dropped == expected


@pytest.fixture
def toy_corpus():
    docs = {
        "q1": "Paris is the capital of France.\n\nIt lies on the Seine.",
        "q2": "Berlin is the capital of Germany.\n\nIt lies on the Spree.",
        "q3": "Rome is the capital of Italy.\n\nIt lies on the Tiber.",
    }
    rows = [
        {"qid": q, "dataset": "toy", "question": f"what is the capital {i}", "source_document": d}
        for i, (q, d) in enumerate(docs.items())
    ]
    return pd.DataFrame(rows)


def test_pool_is_seeded_and_truncated(toy_corpus):
    pytest.importorskip("rank_bm25")
    a = dataset_pool(toy_corpus["source_document"].tolist(), ChunkingSpec(), size=3)
    b = dataset_pool(toy_corpus["source_document"].tolist(), ChunkingSpec(), size=3)
    assert a.chunks == b.chunks and len(a.chunks) == 3
    assert len(a.owners) == len(a.paragraphs) == 3


def test_build_pool_contexts_excludes_own_document(toy_corpus):
    pytest.importorskip("rank_bm25")
    spec = PoolContextSpec(distractor_ratio=1, top_k=5, max_chars=10_000)
    records = build_pool_contexts(toy_corpus, toy_corpus, spec)
    assert [r["qid"] for r in records] == ["q1", "q2", "q3"]
    for record, doc in zip(records, toy_corpus["source_document"], strict=True):
        own = doc.split("\n\n")
        assert all(part in record["context"] for part in own)
        assert record["context"].count("Paris") <= 1
    short = build_pool_contexts(toy_corpus, toy_corpus, PoolContextSpec(top_k=1, max_chars=5))
    assert all(len(r["context"]) <= 5 for r in short)
