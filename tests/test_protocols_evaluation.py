import numpy as np
import pandas as pd
import pytest

from benerag.io import ScoreSource
from benerag.policy import exact_budget_f1
from benerag.protocols.adaptation import AdaptationConfig, evaluate_adaptation
from benerag.protocols.evaluation import (
    Condition,
    Policy,
    RouterSet,
    SplitOutcomes,
    budget_f1,
    budget_served,
    frozen_condition_table,
    pair_differences,
    policy_at_threshold,
    rate_matched_decisions,
)


def outcomes(n=40, seed=0):
    rng = np.random.default_rng(seed)
    llm, rag = rng.random(n), rng.random(n)
    return SplitOutcomes(
        [f"q{i}" for i in range(n)], llm, rag, (rag - llm > 0.05).astype(int), np.array(["a", "b"] * (n // 2))
    )


def test_policy_at_threshold_metrics():
    out = outcomes()
    scores = np.linspace(0, 1, 40)
    p = policy_at_threshold("x", "frozen", scores, 0.5, out)
    m = p.metrics()
    assert m["n_invoke"] == int((scores > 0.5).sum())
    assert np.isclose(m["F1"], np.where(scores > 0.5, out.rag, out.llm).mean())
    assert np.isclose(m["U_call"], m["F1"] - 0.1 * m["RR"])


def test_rate_matched_decisions_top_k_with_ties():
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    d = rate_matched_decisions(scores, 2)
    assert d.sum() == 2 and d[0]
    assert np.array_equal(d, rate_matched_decisions(scores, 2))


def test_budget_f1_matches_core():
    out = outcomes()
    scores = np.random.default_rng(1).random(40)
    p = policy_at_threshold("x", "frozen", scores, 0.5, out)
    core = exact_budget_f1(scores, out.llm, out.rag)
    assert budget_f1({"x": p}, out)["x"] == {"30%": core[0.3], "50%": core[0.5], "70%": core[0.7]}


def test_exact_budget_requires_a_scored_policy():
    out = outcomes()
    fixed = Policy("Always RAG", "fixed", np.ones(len(out.qids), bool), out.rag)
    assert budget_f1({"fixed": fixed}, out) == {}
    with pytest.raises(ValueError, match="scores"):
        budget_served(fixed, out)


def test_dataset_mask_requires_labels():
    out = outcomes()
    out.dataset = None
    with pytest.raises(ValueError, match="dataset"):
        out.dataset_mask("a")


def test_pair_differences_utility():
    out = outcomes()
    a = policy_at_threshold("a", "k", np.linspace(0, 1, 40), 0.3, out)
    b = policy_at_threshold("b", "k", np.linspace(0, 1, 40), 0.7, out)
    res = pair_differences({"a": a, "b": b}, [("a", "b"), ("a", "missing")])
    assert list(res) == ["a - b"]
    expected_u = ((a.served - 0.1 * a.decisions) - (b.served - 0.1 * b.decisions)).mean()
    assert np.isclose(res["a - b"]["U_call"]["mean"], expected_u)


def test_frozen_condition_table_masks():
    out = outcomes()
    mask = out.dataset_mask("a")
    assert np.array_equal(mask, out.dataset == "a")
    rows = frozen_condition_table(
        [Condition("all", out.rag), Condition("a only", out.rag, mask)], out, {"R": (np.linspace(0, 1, 40), 0.5)}
    )
    assert rows[0]["n"] == 40 and rows[1]["n"] == 20
    assert isinstance(rows[1]["RAG_F1"], float)
    assert isinstance(rows[1]["RAG_U"], float)
    assert np.isclose(rows[1]["RAG_F1"], out.rag[mask].mean())
    assert np.isclose(rows[1]["RAG_U"], out.rag[mask].mean() - 0.1)
    router, rag_f1 = rows[0]["R"], rows[0]["RAG_F1"]
    assert isinstance(router, dict) and isinstance(rag_f1, float)
    assert np.isclose(router["dF1_vs_RAG"], router["F1"] - rag_f1)
    assert set(router) >= {"F1", "RR", "U_call", "dF1_vs_RAG"}


def write_scores(tmp_path, stem, frame, values):
    for split in ("val", "test"):
        part = frame[frame["split"] == split]
        pd.DataFrame({"qid": part["qid"], "score": values[part.index]}).to_csv(
            tmp_path / f"{stem}_{split}.csv", index=False
        )
    return ScoreSource.from_stem(tmp_path / stem, name=stem)


def test_evaluate_adaptation_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    n = 60
    frame = pd.DataFrame(
        {
            "qid": [f"q{i}" for i in range(n)],
            "split": ["val", "test"] * (n // 2),
            "llm_f1": rng.random(n),
            "rag_f1": rng.random(n),
        }
    )
    frame["y_benefit"] = (frame["rag_f1"] - frame["llm_f1"] > 0.05).astype(int)
    frozen = write_scores(tmp_path, "frozen", frame, rng.random(n))
    common = write_scores(tmp_path, "common", frame, rng.random(n))
    retrained = write_scores(tmp_path, "BeneRAG", frame, frame["rag_f1"].to_numpy() - frame["llm_f1"].to_numpy())
    routers = RouterSet(
        {"BeneRAG": (frozen, 0.5)},
        [ScoreSource(common.val, common.test, name="F-C")],
        [ScoreSource(retrained.val, retrained.test, name="BeneRAG")],
    )
    config = AdaptationConfig(
        retrained=("BeneRAG",),
        recalibrated=True,
        operating_points=("BeneRAG retrained",),
        common=("F-C",),
        pairs=(("BeneRAG retrained", "common F-C"),),
        budgets=("BeneRAG frozen",),
        budget_pairs=(("BeneRAG retrained", "BeneRAG frozen"),),
        rate_matched={"BeneRAG": "BeneRAG"},
    )
    res = evaluate_adaptation(frame, routers, config)
    labels = [r["row"] for r in res["rows"]]
    assert labels[:2] == ["Always LLM", "Always RAG"]
    assert {
        "BeneRAG frozen",
        "BeneRAG recalibrated",
        "common F-C",
        "BeneRAG retrained",
        "BeneRAG frozen at BeneRAG-retrained RR",
    } <= set(labels)
    matched = next(r for r in res["rows"] if r["row"].endswith("RR"))
    retrained_row = next(r for r in res["rows"] if r["row"] == "BeneRAG retrained")
    assert matched["n_invoke"] == retrained_row["n_invoke"]
    assert list(res["budgets"]) == ["BeneRAG frozen"]
    assert set(res["budget_differences"]["BeneRAG retrained - BeneRAG frozen"]) == {"30%", "50%", "70%"}
    assert list(res["operating_points"]) == ["BeneRAG retrained"]
    frozen_only = evaluate_adaptation(
        frame, routers, AdaptationConfig(retrained=("BeneRAG",), recalibrated=False, operating_points=())
    )
    assert "BeneRAG recalibrated" not in [r["row"] for r in frozen_only["rows"]]
    assert not frozen_only["budgets"] and not frozen_only["pairs"]


def test_score_source_parse():
    s = ScoreSource.parse("F-B=runs/fb_s42@score_benefit")
    assert s.val is not None
    assert s.name == "F-B" and s.column == "score_benefit" and s.val.name == "fb_s42_val.csv"
    assert ScoreSource.parse("X=a/b").column == "score"
