"""Paired question bootstrap, question-cluster bootstrap and seed-level tests (Appendices A.3, F.2 and G.4).

Appendix A.3: test-set comparisons resample per-question paired differences with replacement, B = 10,000 replicates,
seed 42, percentile 95% CIs. The repeated-observation analysis of Appendix F.2 resamples whole questions with all
their repetitions (``per_draw_bootstrap_counts`` / ``per_draw_bootstrap_means``); the five-seed summaries of
Appendices D.1 and G.4 add two-sided seed t-tests.

Index stream. Every bootstrap draws question indices with ``np.random.default_rng(seed)`` as
``rng.integers(0, n, size=(chunk, n))`` per block of ``chunk`` replicates (B = 10,000, seed 42). The block size only
bounds memory: numpy's generator returns the same index stream for any chunk size (``tests/test_stats.py`` checks
this), so chunk sizes of 1, 100, 250 or 500 replicate the same draws. All columns bootstrapped in one call share the
same replicates, which makes differences and seed means paired.

Replicate means. The mean of the resampled values is computed in one of three numerically different but
mathematically equal ways, each the one used for a group of tables:
  "gather"       values[idx].mean over the question axis, one column at a time (the exact-budget and
                 comparison tables; also every single-column bootstrap)
  "gather_rows"  the resampled (replicates x questions x columns) block averaged over questions at once
                 (five-seed exact-budget summaries)
  "counts"       bootstrap counts @ values / n (the five-seed test evaluation of Appendix G.4, the dataset-specific
                 threshold diagnostic of Appendix C.2 and the shared-corpus seed tables)
The difference is floating-point summation order only (about 1e-17); printed values agree for all three. With
"counts" the matrix product can also round differently depending on how many columns are bootstrapped together.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sps

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_CHUNK = 100
CI_PERCENTILES = (2.5, 97.5)


def bootstrap_index_stream(
    rng: np.random.Generator, n: int, n_boot: int = BOOTSTRAP_REPLICATES, chunk: int = BOOTSTRAP_CHUNK
) -> Iterator[np.ndarray]:
    """Index blocks drawn from a given generator.

    Several bootstraps can share one generator: for example per-dataset intervals that resample the datasets one
    after the other from a single ``default_rng(42)``, each dataset continuing the stream where the one before it
    stopped (Figure 3).
    """
    for start in range(0, n_boot, chunk):
        yield rng.integers(0, n, size=(min(chunk, n_boot - start), n))


def bootstrap_index_blocks(
    n: int, n_boot: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED, chunk: int = BOOTSTRAP_CHUNK
) -> Iterator[np.ndarray]:
    """Yield (replicates x n) blocks of resampled question indices, ``chunk`` replicates at a time."""
    yield from bootstrap_index_stream(np.random.default_rng(seed), n, n_boot, chunk)


def per_draw_bootstrap_means(values: ArrayLike, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Replicate means with one ``rng.integers(0, n, n)`` draw per replicate (a different stream from the blocks)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    return np.array([values[rng.integers(0, n, n)].mean() for _ in range(n_boot)])


def per_draw_bootstrap_counts(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(replicates x n) draw counts with one ``rng.integers(0, n, n)`` draw per replicate (float)."""
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)


def bootstrap_counts(idx: np.ndarray, n: int) -> np.ndarray:
    """How often each question is drawn in each replicate of an index block."""
    m = idx.shape[0]
    return np.bincount((idx + n * np.arange(m)[:, None]).ravel(), minlength=m * n).reshape(m, n)


def _gather(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    columns = np.ascontiguousarray(values.T)
    return columns[:, idx].mean(axis=2).T


def _gather_rows(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return values[idx].mean(axis=1)


def _counts(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    n = values.shape[0]
    return bootstrap_counts(idx, n) @ values / n


REDUCERS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "gather": _gather,
    "gather_rows": _gather_rows,
    "counts": _counts,
}


def _as_matrix(values: ArrayLike) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    return matrix[:, None] if matrix.ndim == 1 else matrix


def bootstrap_means(
    values: ArrayLike,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = BOOTSTRAP_CHUNK,
    reducer: str = "gather",
) -> np.ndarray:
    """Replicate means (replicates x columns) of a (questions x columns) matrix or a 1-D vector."""
    matrix = _as_matrix(values)
    n = matrix.shape[0]
    reduce = REDUCERS[reducer]
    blocks = [reduce(matrix, idx) for idx in bootstrap_index_blocks(n, n_boot, seed, chunk)]
    return np.concatenate(blocks, axis=0)


def percentile_ci(replicates: ArrayLike, percentiles: Sequence[float] = CI_PERCENTILES) -> list[float]:
    """Percentile 95% confidence interval [low, high] of bootstrap replicates (Appendix A.3)."""
    low, high = np.percentile(np.asarray(replicates, dtype=float), list(percentiles))
    return [float(low), float(high)]


class BootstrapCI(TypedDict):
    """Mean paired difference and endpoints of its bootstrap confidence interval."""

    mean: float
    ci95: list[float]


def paired_bootstrap_ci(
    diffs: Mapping[str, ArrayLike],
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = BOOTSTRAP_CHUNK,
    reducer: str = "gather",
) -> dict[str, BootstrapCI]:
    """Paired question bootstrap of Appendix A.3: mean and 95% percentile CI of each per-question difference, with
    shared replicates across differences.

    ``diffs`` maps a name to a per-question difference vector (decisions fixed, one entry per question).
    """
    names = list(diffs)
    if not names:
        return {}
    matrix = np.column_stack([np.asarray(diffs[name], dtype=float) for name in names])
    replicates = bootstrap_means(matrix, n_boot, seed, chunk, reducer)
    return {
        name: {"mean": float(matrix[:, j].mean()), "ci95": percentile_ci(replicates[:, j])}
        for j, name in enumerate(names)
    }


def seed_ttest(values: ArrayLike) -> tuple[float, float]:
    """Two-sided one-sample t-test of seed-level values against 0 (seed p-values of Appendices D.1 and G.4): (t, p);
    NaN when undefined."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.std(values, ddof=1) == 0:
        return float("nan"), float("nan")
    result = sps.ttest_1samp(values, 0.0)
    return float(result.statistic), float(result.pvalue)


def mean_sd(values: ArrayLike, ddof: int = 1) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof 1); SD is NaN for fewer than two values."""
    values = np.asarray(values, dtype=float)
    sd = float(np.std(values, ddof=ddof)) if len(values) > ddof else float("nan")
    return float(values.mean()), sd


@dataclass(frozen=True)
class SeedSummary:
    """Across-seed summary of one paired comparison."""

    seeds: tuple[int, ...]
    per_seed_mean: dict[int, float]
    per_seed_ci95: dict[int, list[float]]
    mean: float
    sd: float
    t: float
    p_two_sided: float
    n_positive: int
    pooled_ci95: list[float]


def seed_bootstrap_summary(
    per_seed_diffs: Mapping[int, ArrayLike],
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = BOOTSTRAP_CHUNK,
    reducer: str = "gather",
    point_estimates: Mapping[int, float] | None = None,
) -> SeedSummary:
    """Five-seed summary of a paired comparison (Appendices D.1 and G.4): per-seed paired CIs, seed mean / SD /
    t-test and the pooled CI of the seed-mean difference.

    Every seed is resampled with the same question indices; the pooled replicate bootstraps the per-question
    seed-mean difference as an extra column. ``point_estimates`` overrides the per-seed differences used for the mean / SD / t-test (for example
    F1(policy) - F1(reference) computed from the two means); by default they are the means of the per-question
    differences.
    """
    seeds = tuple(per_seed_diffs)
    columns = [np.asarray(per_seed_diffs[s], dtype=float) for s in seeds]
    columns.append(np.mean(columns, axis=0))
    matrix = np.column_stack(columns)
    replicates = bootstrap_means(matrix, n_boot, seed, chunk, reducer)
    k = len(seeds)
    pooled_rep = replicates[:, k]
    gains = (
        np.array([float(point_estimates[s]) for s in seeds])
        if point_estimates is not None
        else np.array([columns[j].mean() for j in range(k)])
    )
    mean, sd = mean_sd(gains)
    t, p = seed_ttest(gains)
    return SeedSummary(
        seeds=seeds,
        per_seed_mean={s: float(gains[j]) for j, s in enumerate(seeds)},
        per_seed_ci95={s: percentile_ci(replicates[:, j]) for j, s in enumerate(seeds)},
        mean=mean,
        sd=sd,
        t=t,
        p_two_sided=p,
        n_positive=int((gains > 0).sum()),
        pooled_ci95=percentile_ci(pooled_rep),
    )
