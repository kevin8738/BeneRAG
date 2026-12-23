import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from benerag.metrics import (
    auroc,
    correctness_auroc,
    fixed_policy_metrics,
    per_question_utility,
    policy_metrics,
    u_call,
    weighted_mann_whitney,
)

OUT = {
    "llm_f1": np.array([0.0, 1.0, 0.5, 0.2]),
    "rag_f1": np.array([1.0, 0.0, 0.5, 0.6]),
    "llm_em": np.array([0, 1, 0, 0]),
    "rag_em": np.array([1, 0, 0, 1]),
}


def test_policy_metrics():
    m = policy_metrics([True, False, False, True], OUT)
    assert m["F1"] == pytest.approx((1.0 + 1.0 + 0.5 + 0.6) / 4)
    assert m["RR"] == 0.5
    assert m["U_call"] == u_call(m["F1"], m["RR"]) == pytest.approx(m["F1"] - 0.05)
    assert m["EM"] == 0.75
    assert m["n_invoke"] == 2


def test_fixed_policies_and_utility():
    base = fixed_policy_metrics(OUT)
    assert base["Always RAG"]["RR"] == 1.0
    assert base["Always LLM"]["F1"] == pytest.approx(1.7 / 4)
    assert base["Oracle"]["F1"] == pytest.approx((1.0 + 1.0 + 0.5 + 0.6) / 4)
    use = np.array([True, False, False, True])
    utility = per_question_utility(np.where(use, OUT["rag_f1"], OUT["llm_f1"]), use)
    np.testing.assert_allclose(utility, [0.9, 1.0, 0.5, 0.5])
    assert utility.mean() == pytest.approx(policy_metrics(use, OUT)["U_call"])


def test_auroc_ties_count_half():
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75


def test_correctness_auroc():
    scores = np.array([0.9, 0.1, 0.5, 0.4])
    assert correctness_auroc(OUT["llm_f1"], scores) == auroc([1, 0, 0, 1], scores)


def test_weighted_mann_whitney_matches_sklearn_and_resampling():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 2)
    u, pairs = weighted_mann_whitney(s, y, np.ones(200))
    assert u[0] / pairs[0] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    idx = rng.integers(0, 200, 200)
    u, pairs = weighted_mann_whitney(s, y, np.bincount(idx, minlength=200))
    assert u[0] / pairs[0] == pytest.approx(roc_auc_score(y[idx], s[idx]), abs=1e-12)


def test_policy_metrics_dataframe_and_vector_utility():
    import pandas as pd

    decisions = np.array([True, False, False, True])
    frame = pd.DataFrame(OUT)
    assert policy_metrics(decisions, frame) == policy_metrics(decisions, OUT)
    f1 = np.array([0.3333333333333333, 1.0, 0.0])
    rr = np.array([0.7, 0.5, 0.3])
    np.testing.assert_array_equal(u_call(f1, rr), [u_call(float(f), float(r)) for f, r in zip(f1, rr, strict=True)])
