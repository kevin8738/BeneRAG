import numpy as np
import pytest

from benerag.analysis.budgets import (
    BUDGET_KEYS,
    budget_row,
    five_seed_differences,
    paired_budget_differences,
    served_at_budgets,
)
from benerag.analysis.diagnostics import RowSpec, supervision_diagnostics
from benerag.analysis.retrained_variants import always_rag_row, own_threshold_row
from benerag.analysis.threshold_sweep import threshold_sweep
from benerag.io import ScoreRegistry
from tests.helpers import toy_frame, write_run


def test_budget_row_and_oracle():
    llm = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0])
    rag = np.array([1.0, 1.0, 0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0])
    oracle = budget_row(rag - llm, llm, rag)
    assert oracle["F1@50%"] == pytest.approx(np.maximum(llm, rag).mean())
    assert set(oracle) == set(BUDGET_KEYS)


def test_paired_differences_of_identical_scores_are_zero():
    rng = np.random.default_rng(1)
    llm, rag, s = rng.random(50), rng.random(50), rng.random(50)
    diffs = paired_budget_differences(s, s, llm, rag, n_boot=50)
    assert all(d["mean"] == 0 and d["ci95"] == [0.0, 0.0] for d in diffs.values())


def test_five_seed_differences_are_seed_means():
    rng = np.random.default_rng(2)
    llm, rag = rng.random(40), rng.random(40)
    a = {s: served_at_budgets(rag - llm + 0.01 * s, llm, rag) for s in range(3)}
    b = {s: served_at_budgets(rng.random(40), llm, rag) for s in range(3)}
    out = five_seed_differences(a, b)
    expected = np.mean([(a[s]["F1@50%"] - b[s]["F1@50%"]).mean() for s in range(3)])
    assert out["F1@50%"] == pytest.approx(expected) and out["F1@50%"] > 0


def test_threshold_sweep_alpha_table():
    rng = np.random.default_rng(3)
    llm, rag = rng.random(200), rng.random(200)
    sweep = threshold_sweep((rag - llm) / 2 + 0.5, llm, rag, 0.57)
    curve, row = sweep["curve"], sweep["alpha_0.1"]
    assert isinstance(curve, dict) and isinstance(row, dict)
    tau, f1 = curve["tau"], curve["f1"]
    best, selected = row["best_U_call"], row["U_call_at_tau_star"]
    assert isinstance(tau, list) and len(tau) == 101
    assert isinstance(best, float) and isinstance(selected, float) and best >= selected
    assert isinstance(f1, list) and sweep["peak_F1"] == max(f1)


def test_supervision_diagnostics_rows(tmp_path):
    frame = toy_frame(80, 60)
    margin = (frame["rag_f1"] - frame["llm_f1"]).to_numpy()
    write_run(tmp_path, "benerag_s42", frame, margin * 0.4 + 0.5)
    write_run(tmp_path, "fc_s42", frame, 1 - frame["llm_f1"].to_numpy() * 0.8)
    val, test = (frame[frame["split"] == s].reset_index(drop=True) for s in ("val", "test"))
    rows = (
        RowSpec("BeneRAG", "learned", "benerag"),
        RowSpec("F-C RR-matched", "rate_matched", "fc", options={"target": "benerag"}),
        RowSpec("Agreement", "trigger", rule="midpoints", options={"trigger": "agreement"}),
    )
    out = supervision_diagnostics(ScoreRegistry(tmp_path), val, test, rows)
    assert out["BeneRAG"]["benefit_AUROC"] == pytest.approx(1.0)
    tau = out["Agreement"]["tau"]
    assert tau in {1.5, 2.5}
    assert out["Agreement"]["RR"] == pytest.approx((test["n_unique_answers"] > tau).mean())
    assert {"correctness_AUROC", "EM", "U_call", "tau"} <= set(out["F-C RR-matched"])


def test_own_threshold_row_and_always_rag():
    frame = toy_frame(60, 40)
    val, test = (frame[frame["split"] == s].reset_index(drop=True) for s in ("val", "test"))
    score = lambda f: ((f["rag_f1"] - f["llm_f1"]) * 0.4 + 0.5).to_numpy()  # noqa: E731
    row = own_threshold_row(score(val), score(test), val, test)
    assert row["AUROC"] == pytest.approx(1.0) and row["F1"] == pytest.approx(
        np.maximum(test.llm_f1, test.rag_f1).mean()
    )
    assert always_rag_row(test)["U_call"] == pytest.approx(test["rag_f1"].mean() - 0.1)
