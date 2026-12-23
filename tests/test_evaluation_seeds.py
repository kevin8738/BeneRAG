import numpy as np
import pytest

from benerag.analysis.five_seed_test import five_seed_test_evaluation
from benerag.analysis.thresholds import per_dataset_threshold
from benerag.io import ScoreRegistry
from tests.helpers import toy_frame, write_run

SEEDS = (42, 43, 44)


def setup_runs(tmp_path, estimators, n_val=150, n_test=120):
    frame = toy_frame(n_val, n_test, seed=7)
    rng = np.random.default_rng(0)
    margin = (frame["rag_f1"] - frame["llm_f1"]).to_numpy()
    for i, est in enumerate(estimators):
        for s in SEEDS:
            noise = rng.normal(0, 0.1 + 0.2 * i, len(frame))
            write_run(tmp_path, f"{est}_s{s}", frame, np.clip(0.5 + 0.4 * margin + noise, 0, 1))
    val, test = (frame[frame["split"] == p].reset_index(drop=True) for p in ("val", "test"))
    return ScoreRegistry(tmp_path), val, test


def test_five_seed_test_evaluation(tmp_path):
    registry, val, test = setup_runs(tmp_path, ["benerag", "qb"])
    out = five_seed_test_evaluation(registry, val, test, seeds=SEEDS)
    f1 = [out["per_seed"][s]["F1"] for s in SEEDS]
    assert out["mean_F1"] == pytest.approx(np.mean(f1)) and out["sd_F1"] == pytest.approx(np.std(f1, ddof=1))
    lo, hi = out["gain_pooled_ci95"]
    assert lo <= out["gain_vs_always_rag"] <= hi
    assert out["gain_vs_always_rag"] == pytest.approx(np.mean(f1) - test["rag_f1"].mean())
    assert out["benefit_label_rate"] == test["y_benefit"].mean() and 0 < out["qb_linspace_tau_s42"] < 1


def test_per_dataset_threshold(tmp_path):
    registry, val, test = setup_runs(tmp_path, ["benerag"])
    out = per_dataset_threshold(
        registry.scores("benerag_s42", "val", val["qid"]),
        registry.scores("benerag_s42", "test", test["qid"]),
        val,
        test,
    )
    assert set(out["tau_dataset"]) == {"squad_v1", "hotpot_qa", "adversarial_qa"}
    assert out["dF1"]["ci95"][0] <= out["dF1"]["mean"] <= out["dF1"]["ci95"][1]
    assert {"tau_pooled", "RR_pooled", "RR_dataset", "dU_call"} <= set(out)
