import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from benerag.analysis.input_swap import (
    input_swap_analysis,
    question_score_deciles,
    split_observations,
    swapped_texts,
    within_dataset_derangement,
)
from benerag.metrics import weighted_mann_whitney
from benerag.router.serialize import serialize_observation


def test_split_and_swap():
    texts = [serialize_observation(f"q{i}?", [f"a{i}", "b", "c"], 0.5) for i in range(3)]
    questions, blocks, ok = split_observations(texts)
    assert ok and questions[0] == "Question: q0?" and blocks[0].startswith("\nSample 1: a0")
    answer_swapped, question_swapped = swapped_texts(texts, np.array([1, 2, 0]))
    assert answer_swapped[0] == "Question: q0?" + blocks[1]
    assert question_swapped[0] == "Question: q1?" + blocks[0]


def test_derangement_stays_within_dataset():
    datasets = np.array(["a", "b", "a", "b", "a", "c", "c"])
    partner, ok = within_dataset_derangement(datasets)
    assert ok and (datasets[partner] == datasets).all() and (partner != np.arange(7)).all()


def test_mann_whitney_matches_sklearn():
    rng = np.random.default_rng(0)
    scores, labels = rng.integers(0, 5, 60).astype(float), rng.integers(0, 2, 60)
    u, pairs = weighted_mann_whitney(scores, labels, np.ones((1, 60)))
    assert u[0] / pairs[0] == pytest.approx(roc_auc_score(labels, scores))


def test_input_swap_analysis_small():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 200)
    router = labels + rng.normal(0, 0.5, 200)
    question_only = rng.random(200)
    swaps = {"original": router, "answer_swapped": rng.random(200), "question_swapped": router}
    out = input_swap_analysis(labels, router, question_only, swaps, n_boot=200)
    assert out["original"]["point"] == out["question_swapped"]["point"]
    assert out["original_minus_answer_swapped"]["point"] == out["original"]["point"] - out["answer_swapped"]["point"]
    assert out["original"]["ci95"][0] <= out["original"]["point"] <= out["original"]["ci95"][1]
    assert len(question_score_deciles(question_only)) == 10
