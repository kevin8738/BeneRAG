import numpy as np
import pandas as pd
import pytest

from benerag.policy import exact_budget_masks
from benerag.transfer.budgets import budget_differences, ci_counts
from benerag.transfer.datasets import budget_counts, evaluate_dataset, evaluate_population, subset_masks
from benerag.transfer.frozen import frozen_operating_point, oracle_headroom
from benerag.transfer.recalibration import (
    calibration_splits,
    calibration_study,
    matched_budget_f1,
    recalibration_rules,
    summarize_rules,
)
from benerag.transfer.seeds import frozen_gain, seed_summary
from benerag.transfer.study import Instance, generator_transfer_study


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 300
    llm = rng.choice([0.0, 0.5, 1.0], n)
    rag = rng.choice([0.0, 0.5, 1.0], n)
    score = np.clip(0.5 + 0.4 * (rag - llm) + rng.normal(0, 0.2, n), 0, 1)
    return llm, rag, score


def test_frozen_operating_point(toy):
    llm, rag, score = toy
    r = frozen_operating_point(llm, rag, score, 0.5)
    use = score > 0.5
    served = np.where(use, rag, llm)
    assert r["F1"] == pytest.approx(served.mean()) and r["RR"] == pytest.approx(use.mean())
    assert r["dF1"] == pytest.approx(r["F1"] - rag.mean())
    assert r["dU"] == pytest.approx(r["dF1"] + 0.1 * (1 - r["RR"]))
    assert r["dF1_CI"][0] <= r["dF1"] <= r["dF1_CI"][1]
    assert oracle_headroom(llm, rag) == pytest.approx(np.maximum(llm, rag).mean() - rag.mean())


def test_budget_differences_use_paper_masks(toy):
    llm, rag, score = toy
    other = score[::-1].copy()
    res = budget_differences(llm, rag, score, other)
    a, b = exact_budget_masks(score), exact_budget_masks(other)
    assert set(res) == {"30%", "50%", "70%"}
    assert np.array_equal(res["50%"], np.where(a[0.5], rag, llm) - np.where(b[0.5], rag, llm))
    # A budget reported alone keeps the tie-break draw of the full comparison.
    assert np.array_equal(budget_differences(llm, rag, score, other, budgets=(0.5,))["50%"], res["50%"])
    counts = ci_counts(
        [
            {"mean": 0.1, "ci95": [0.05, 0.2]},
            {"mean": -0.1, "ci95": [-0.2, -0.01]},
            {"mean": 0.01, "ci95": [-0.02, 0.03]},
        ]
    )
    assert counts == {"point_above_zero": 2, "ci_above_zero": 1, "ci_below_zero": 1, "of": 3}


def test_recalibration_rules(toy):
    llm, rag, score = toy
    splits = calibration_splits(len(llm), n_splits=4)
    assert all(np.array_equal(a, b) for a, b in zip(splits, calibration_splits(len(llm), n_splits=4), strict=True))
    rows = recalibration_rules(llm, rag, score, splits, 0.5, n_cal=100)
    assert set(rows["rule"]) == {"frozen", "U_call", "F1 preservation"} and len(rows) == 12
    frozen = rows[rows["rule"] == "frozen"]
    ev = splits[0][100:]
    use = score[ev] > 0.5
    assert frozen["dF1"].iloc[0] == pytest.approx(np.where(use, rag[ev], llm[ev]).mean() - rag[ev].mean())
    summary = summarize_rules(rows)
    assert summary["frozen"]["RR_mean"] == pytest.approx(frozen["RR"].mean())


def test_calibration_study(toy):
    llm, rag, score = toy
    r = calibration_study(score, np.zeros(len(llm)), llm, rag, 0.5, n_cal=100, n_splits=3)
    assert r["n_eval"] == len(llm) - 100 and r["repeats"] == 3
    assert r["recalibration_change_dF1"] == pytest.approx(r["dF1_mean"] - r["fix_dF1_mean"])
    assert matched_budget_f1(score, llm, rag) == r["F1@RR50_F"]


def test_seed_summary(toy):
    llm, rag, score = toy
    scores = {1: score, 2: score[::-1].copy(), 3: score**2}
    taus = {1: 0.5, 2: 0.5, 3: 0.3}
    r = seed_summary(llm, rag, scores, taus)
    gains = [frozen_gain(llm, rag, scores[s], taus[s]) for s in scores]
    assert gains[0] == pytest.approx((np.where(score > 0.5, rag, llm) - rag).mean())
    assert r["dF1_mean"] == pytest.approx(np.mean(gains)) and r["dF1_sd"] == pytest.approx(np.std(gains, ddof=1))
    assert r["n_pos"] == sum(g > 0 for g in gains)


def test_generator_transfer_study(toy):
    llm, rag, score = toy
    scores = {"benerag": score, "fc": score[::-1].copy(), "qb": np.sort(score)}
    targets = [Instance("t1", llm, rag, scores), Instance("t2", rag, llm, scores)]
    res = generator_transfer_study(
        Instance("source", llm, rag, {"benerag": score}), targets, 0.5, n_cal=100, n_splits=2
    )
    assert res["instances"] == ["source", "t1", "t2"] and set(res["frozen"]) == {"source", "t1", "t2"}
    assert set(res["recalibration"]) == set(res["headroom"]) == {"t1", "t2"}
    assert set(res["budgets"]["t1"]["benerag - qb"]) == {"50%"}
    assert res["budget_counts"]["benerag - fc"]["of"] == 6 and res["budget_counts"]["benerag - qb"]["of"] == 2


def test_dataset_population(toy):
    llm, rag, score = toy
    scores = {"BeneRAG": score, "F-B": score[::-1].copy(), "F-C": np.sort(score)}
    taus = {"BeneRAG": 0.5, "F-B": 0.2, "F-C": 0.4}
    r = evaluate_population(llm, rag, scores, taus)
    assert r["BeneRAG"]["vs_RAG"]["mean"] == pytest.approx(r["BeneRAG"]["F1"] - rag.mean())
    assert r["BeneRAG minus F-C"]["mean"] == pytest.approx(r["BeneRAG"]["F1"] - r["F-C"]["F1"])
    assert set(r["budget BeneRAG minus F-C"]) == {"30%", "50%", "70%"} and "F-B" not in r
    masks = subset_masks(["a", "b", "c"], {"b"})
    assert masks["heldout"].tolist() == [True, False, True]
    results = {d: {"all": r, "heldout": r} for d in ("triviaqa", "nq", "musique")}
    assert budget_counts(results, "F-B")["of"] == 9


def test_triviaqa_exclusion_check(toy):
    llm, rag, score = toy
    frame = pd.DataFrame({"qid": [str(i) for i in range(len(llm))], "llm_f1": llm, "rag_f1": rag})
    scores = {"BeneRAG": score, "F-B": score[::-1].copy(), "F-C": np.sort(score)}
    taus = {"BeneRAG": 0.5, "F-B": 0.2, "F-C": 0.4}
    development = {str(i) for i in range(50)}
    res = evaluate_dataset("triviaqa", frame, scores, taus, development)
    assert set(res) == {"heldout", "development", "all"}
    assert res["heldout"]["n"] == len(llm) - 50 and res["development"]["n"] == 50
    served = np.where(score > 0.5, rag, llm)
    all_questions = res["all"]
    assert "BeneRAG" not in all_questions
    assert all_questions["vs_RAG"]["mean"] == pytest.approx((served - rag).mean())
    assert set(evaluate_dataset("nq", frame, scores, taus, development)) == {"all"}
