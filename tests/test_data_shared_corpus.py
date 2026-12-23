import numpy as np
import pandas as pd
import pytest

from benerag.data import shared_corpus as sc
from benerag.data.dense import dense_context_record, dense_ranking, pool_record

TEXTS = ["the cat sat on the mat", "a dog in the park", "cats and dogs and cats", "rome is the capital of italy"]


def test_bm25_matrix_matches_rank_bm25():
    rank_bm25 = pytest.importorskip("rank_bm25")
    matrix, terms = sc.build_bm25_matrix(TEXTS)
    retriever = sc.SharedRetriever(matrix, terms)
    reference = rank_bm25.BM25Okapi([t.split() for t in TEXTS])
    for question in ("cats and the mat", "capital of italy", "unknown words"):
        assert np.allclose(retriever.scores([question])[0], reference.get_scores(question.split()), atol=1e-12)


def test_search_orders_by_score_then_id():
    matrix, terms = sc.build_bm25_matrix(TEXTS)
    hits = sc.SharedRetriever(matrix, terms).search_many(["cats"], 2)[0]
    assert hits[0][0] == 2 and len(hits) == 2
    assert sc.SharedRetriever(matrix, terms).search_many(["cats"], 0) == [[]]


def test_squad_questions_and_passages():
    corpus = pd.DataFrame(
        {
            "dataset": ["squad_v1", "squad_v1", "hotpot_qa"],
            "qid": ["a", "b", "c"],
            "question": ["q", "q", "q"],
            "gold_answers": ["['x']"] * 3,
            "source_document": ["D1", "D1", "D2"],
        }
    )
    split = {"b": "test", "a": "train", "c": "val"}
    questions, passages = sc.squad_questions_and_passages(corpus, split)
    assert passages["passage_id"].tolist() == [0] and questions["passage_id"].tolist() == [0, 0]
    assert questions["qid"].tolist() == ["a", "b"] and questions["split"].tolist() == ["train", "test"]
    assert questions.columns.tolist() == ["qid", "split", "question", "gold_answers", "passage_id"]


def test_budget_choice_is_smallest_budget_keeping_99_percent():
    report = {
        "none": {"answer_containment": 0.80},
        "256": {"answer_containment": 0.70},
        "384": {"answer_containment": 0.793},
        "512": {"answer_containment": 0.795},
    }
    chosen, threshold = sc.choose_budget(report, budgets=(256, 384, 512, None))
    assert (chosen, threshold) == (384, 0.99 * 0.80)
    assert sc.contains_gold("It is in New York City", "['New York']")
    assert not sc.contains_gold("York, New", "['New York']")


def test_containment_table_keeps_answers_aligned_with_passages():
    class Words:
        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, tokens, **kwargs):
            return " ".join(tokens)

    rows = pd.DataFrame({"gold_answers": ["['London']", "['Paris']"], "passage_ids": [[0], [1]]})
    report = sc.containment_table(rows, np.array(["London UK", "France Paris"]), Words(), budgets=(1, None))
    assert report["1"] == {"answer_containment": 0.5, "mean_actual_context_tokens": 1.0}
    assert report["none"] == {"answer_containment": 1.0, "mean_actual_context_tokens": 2.0}


def test_dense_ranking_ties_and_records():
    assert dense_ranking([0.2, 0.9, 0.9, 0.1]) == [1, 2, 0, 3]
    pool = pool_record("q", TEXTS, 1)
    assert len(pool["pool_sha256"]) == 64 and pool["n_own"] == 1
    dense_rec = dense_context_record(pool, [3, 0, 1, 2])
    assert dense_rec["context"].startswith("rome is the capital")
