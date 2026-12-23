import numpy as np
import pytest

from benerag.stats import (
    bootstrap_counts,
    bootstrap_index_blocks,
    bootstrap_means,
    mean_sd,
    paired_bootstrap_ci,
    seed_bootstrap_summary,
    seed_ttest,
)


@pytest.mark.parametrize("n", [7, 1000, 4418])
def test_chunk_size_does_not_change_the_draws(n):
    blocks = {c: np.concatenate(list(bootstrap_index_blocks(n, n_boot=600, chunk=c))) for c in (1, 100, 250, 500)}
    one_call = np.random.default_rng(42).integers(0, n, size=(600, n))
    for c, idx in blocks.items():
        assert np.array_equal(idx, one_call), c


def test_counts_match_indices():
    idx = np.array([[0, 0, 2], [1, 2, 2]])
    assert bootstrap_counts(idx, 3).tolist() == [[2, 0, 1], [0, 1, 2]]


def test_reducers_agree_up_to_summation_order():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(500, 3))
    ref = bootstrap_means(d, n_boot=300)
    for reducer in ("gather_rows", "counts"):
        np.testing.assert_allclose(bootstrap_means(d, n_boot=300, reducer=reducer), ref, rtol=0, atol=1e-14)


def test_paired_bootstrap_ci_matches_manual_loop():
    rng = np.random.default_rng(5)
    d = rng.normal(0.1, 1.0, 300)
    out = paired_bootstrap_ci({"x": d}, n_boot=2000)["x"]
    gen = np.random.default_rng(42)
    means = np.array([d[gen.integers(0, 300, 300)].mean() for _ in range(2000)])
    assert out["mean"] == d.mean()
    np.testing.assert_allclose(out["ci95"], np.percentile(means, [2.5, 97.5]), rtol=0, atol=1e-15)


def test_seed_level_helpers():
    t, p = seed_ttest([1.0, 2.0, 3.0])
    assert t == pytest.approx(2.0 / (1.0 / np.sqrt(3)))
    assert 0 < p < 0.1
    assert all(np.isnan(seed_ttest([1.0, 1.0])))
    assert mean_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)


def test_seed_summary_pooled_ci_of_the_seed_mean():
    rng = np.random.default_rng(9)
    per_seed = {s: rng.normal(0.05, 0.3, 400) for s in (42, 43, 44)}
    a = seed_bootstrap_summary(per_seed, n_boot=500)
    assert a.seeds == (42, 43, 44)
    seed_mean = np.mean([per_seed[s] for s in per_seed], axis=0)
    gen = np.random.default_rng(42)
    means = np.array([seed_mean[gen.integers(0, 400, 400)].mean() for _ in range(500)])
    np.testing.assert_allclose(a.pooled_ci95, np.percentile(means, [2.5, 97.5]), atol=1e-12)
    assert a.per_seed_ci95[42][0] < a.per_seed_mean[42] < a.per_seed_ci95[42][1]
