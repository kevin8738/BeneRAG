import json

import numpy as np
import pandas as pd
import pytest

from benerag.analysis.confidence import (
    confidence_bins,
    contains,
    kappa,
    label_stability,
    reliability,
    score_calibration,
)
from benerag.analysis.within_question import (
    RepeatMatrices,
    concordance,
    decision_exchange_table,
    observation_rows,
    within_auroc,
)


def test_confidence_bins_edges():
    assert confidence_bins(np.array([0.0, 0.09, 0.1, 0.95, 1.0])).tolist() == [0, 0, 1, 9, 9]


def test_reliability_perfect_calibration():
    conf = np.repeat([0.05, 0.95], 100)
    correct = np.concatenate([np.zeros(100), np.ones(100)])
    correct[:5], correct[-5:] = 1, 0
    m = reliability(conf, correct)
    assert m["ece"] == pytest.approx(0.0, abs=1e-12) and m["auroc"] > 0.9


def test_score_calibration_constant_baseline():
    z = np.array([0, 1, 0, 1], float)
    cal = score_calibration(np.full(4, 0.5), z)
    assert cal["Brier"] == pytest.approx(cal["Brier_constant"]) and cal["ECE"] == pytest.approx(0.0)


def test_kappa_and_contains():
    a = np.array([1, 0, 1, 0])
    assert kappa(a, a) == 1.0
    assert contains("the Eiffel tower, Paris", "eiffel tower") and not contains("towers", "tower")
    assert not contains("anything", "")


def test_label_stability_identical_samples():
    branches = pd.DataFrame(
        {
            "llm_answers": [json.dumps(["a"] * 5), json.dumps(["b"] * 5), json.dumps(["b"] * 5)],
            "gold_answers": ["['a']"] * 3,
            "rag_answer": ["a"] * 3,
        }
    )
    out = label_stability(branches, np.array([1.0, 1.0, 0.0]))
    assert all(r["agreement"] == 1.0 for r in out["sampling_stability"].values())
    assert out["answer_form_proxy_share"] == 0.0 and out["rows_with_5_samples"] == 3
    assert out["margin_changed_share"] == {0.0: 0.0, 0.10: 0.0}


def repeat_table():
    rows = []
    rng = np.random.default_rng(0)
    for q in range(6):
        for r in range(5):
            llm = float(rng.choice([0.0, 1.0]))
            rows.append(
                {
                    "qid": f"q{q}",
                    "rep": r,
                    "block": -1 if q < 3 else 0,
                    "samples": ["a", "b", "c"],
                    "conf": float(rng.random()),
                    "final": "a",
                    "llm_f1": llm,
                }
            )
    built = observation_rows(rows, {f"q{q}": "Question?" for q in range(6)}, [-1, 0])
    built["rag_f1"] = 0.5
    for name in ("benerag", "fb", "fc", "qb"):
        built[f"score_{name}"] = 1 - built["llm_f1"] + rng.normal(0, 0.01, len(built))
    built["score_qb"] = built.groupby("qid")["score_qb"].transform("first")
    return built


def test_observation_rows_texts():
    built = repeat_table()
    assert built["text"].iloc[0].startswith("Question: Question?\nSample 1: a")
    assert set(built["source"]) == {"original", "extension"}


def test_within_question_auroc_and_exchange():
    built = repeat_table()
    cols = {"BeneRAG": "score_benerag", "F-B": "score_fb", "F-C": "score_fc", "Q-B": "score_qb"}
    mat = RepeatMatrices(built, cols)
    np.testing.assert_allclose(mat.exchanged(np.ones((mat.n, 5), bool)), np.full((mat.n, 5), 0.5))
    wq = within_auroc(mat)
    assert wq["auroc"]["BeneRAG"]["pooled_AUROC"] == pytest.approx(1.0)
    assert set(wq["contrasts"]) == {"BeneRAG - F-C", "BeneRAG - F-B"}
    assert concordance(np.array([2.0, 1.0, 1.0]), np.array([True, False, True])) == 1.5
    t12 = decision_exchange_table(built, cols, 0.5)
    assert t12["n_questions"] == 3 and "Q-B_question_only_RR_matched" in t12["BeneRAG"]
