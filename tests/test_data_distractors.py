import numpy as np
import pandas as pd
import pytest

from benerag.data.distractors import (
    NO_DOCUMENT,
    DistractorPool,
    corpus_contexts,
    dataset_contexts,
    dataset_pool,
    distinct_documents,
    mine_distractors,
    pool_statistics,
)

pytest.importorskip("rank_bm25")

DOCS = [f"Document {i} talks about topic{i}. It mentions city{i % 3} and river{i % 5}." for i in range(12)]
ROWS = pd.DataFrame(
    {
        "qid": [f"q{i}" for i in range(24)],
        "dataset": "toy",
        "question": [f"Which river is near city{i % 3}?" for i in range(24)],
        "source_document": [DOCS[i // 2] for i in range(24)],
    }
)


def test_pool_is_seeded_and_bounded():
    a, b = dataset_pool(distinct_documents(ROWS), size=10), dataset_pool(ROWS["source_document"], size=10)
    assert a.chunks == b.chunks and np.array_equal(a.owners, b.owners)
    assert len(a.chunks) == 10
    order = np.random.default_rng(42).permutation(12)
    assert a.owners[0] == order[0]
    assert a.doc_index[DOCS[0]] == 0 and len(a.doc_index) == 12


def test_mined_distractors_exclude_own_document_and_own_chunks():
    pool = DistractorPool(["own a", "x", "y", "own a", "z"], np.array([0, 1, 2, 3, 0]), [""] * 5, {}, None)
    scores = np.array([9.0, 1.0, 5.0, 8.0, 7.0])
    candidates, kept = mine_distractors(pool, scores, 1, 0, {"own a"}, ratio=2)
    assert set(candidates.tolist()) == {2, 3}
    assert [pool.chunks[j] for j in kept] == ["y"]


def test_context_records_do_not_depend_on_workers_and_keep_row_order():
    serial = list(dataset_contexts(ROWS, workers=1))
    parallel = list(dataset_contexts(ROWS, workers=2))
    assert serial == parallel
    assert [r["qid"] for r in serial] == ROWS["qid"].tolist()
    first = serial[0]
    assert set(first) == {"qid", "context", "n_own", "n_dist"}
    assert first["n_dist"] <= 5 * first["n_own"]
    assert len(first["context"]) <= 700


def test_question_without_document_gets_empty_context():
    rows = ROWS.copy()
    rows.loc[0, "source_document"] = "   "
    record = next(iter(dataset_contexts(rows)))
    assert record == {"qid": "q0", "context": ""}


def test_pool_statistics_counts_changed_top3():
    records = list(dataset_contexts(ROWS))
    stats = pool_statistics(records, ROWS.set_index("qid"))
    assert stats["questions"] == 24 and stats["own_chunks_median"] == 2.0
    assert 0 <= stats["top3_changed_share"] <= 1 and stats["pool_over_own_mean"] >= 1.0


def test_corpus_contexts_restricts_targets_but_not_pools():
    full = {r["qid"]: r for r in corpus_contexts(ROWS)}
    subset = list(corpus_contexts(ROWS, qids=["q3", "q7"]))
    assert [r["qid"] for r in subset] == ["q3", "q7"]
    assert all(r == full[r["qid"]] for r in subset)
    assert NO_DOCUMENT == -1
