import numpy as np

from benerag.protocols.evaluation import SplitOutcomes, policy_at_threshold
from benerag.protocols.seeds import (
    budget_aggregate,
    budget_seed_summary,
    budget_served_by_seed,
    own_threshold_aggregate,
    own_threshold_seed_cis,
)

SEEDS = (1, 2, 3)


def setup():
    rng = np.random.default_rng(0)
    n = 30
    test = SplitOutcomes([f"q{i}" for i in range(n)], rng.random(n), rng.random(n))
    policies = {
        name: {s: policy_at_threshold(name, "retrained", rng.random(n), 0.4, test) for s in SEEDS}
        for name in ("A", "B")
    }
    return test, policies


def test_aggregates():
    test, policies = setup()
    served = budget_served_by_seed(policies, test)
    agg = budget_aggregate(served, "B", SEEDS)
    a30 = np.array([served["A"][s]["30%"].mean() for s in SEEDS])
    b30 = np.array([served["B"][s]["30%"].mean() for s in SEEDS])
    assert np.isclose(agg["A 30%"]["mean"], a30.mean())
    assert np.isclose(agg["A - B 30%"]["mean"], (a30 - b30).mean())
    own = own_threshold_aggregate(policies, test, "B", SEEDS)
    f1 = np.array([policies["A"][s].metrics()["F1"] for s in SEEDS])
    assert np.isclose(own["A"]["F1_mean"], f1.mean())
    assert np.isclose(own["A"]["minus_AlwaysRAG_mean"], f1.mean() - test.rag.mean())
    assert "A - B" in own and "B - A" not in own


def test_seed_cis_structure():
    test, policies = setup()
    out = own_threshold_seed_cis(policies, test, "A", "B", SEEDS)
    assert set(out) == {"minus B", "minus Always RAG"}
    c = out["minus Always RAG"]
    assert c["n_positive"] <= 3 and c["n_ci_includes_0"] <= 3
    assert c["pooled_ci95"][0] <= c["mean"] <= c["pooled_ci95"][1]


def test_budget_seed_summary_mean_and_pooled_interval():
    test, policies = setup()
    served = budget_served_by_seed(policies, test)
    out = budget_seed_summary(served, "A", "B", SEEDS)
    expected = np.mean([(served["A"][s]["50%"] - served["B"][s]["50%"]).mean() for s in SEEDS])
    assert np.isclose(out["50%"]["mean"], expected)
    assert out["50%"]["pooled_ci95"][0] <= out["50%"]["mean"] <= out["50%"]["pooled_ci95"][1]
