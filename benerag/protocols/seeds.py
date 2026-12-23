"""Five-seed router retraining on the shared SQuAD corpus (Table G.1; Appendix G.4; Section 4.4 five-seed sentence).

For every estimator and seed: the own validation threshold (Appendix C.2) and the exact 30/50/70% budgets on the
test questions. Seed-level statistics are means, sample SDs and two-sided one-sample t-tests over the five
seed-matched differences (the paired t-tests of Table G.1); question-level intervals are paired bootstraps that
resample the same questions for every seed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np

from benerag.io import ScoreSource
from benerag.policy import BUDGETS, budget_label
from benerag.protocols.evaluation import Policy, SplitOutcomes, budget_served, policy_at_threshold, threshold_on
from benerag.router import SEEDS
from benerag.stats import bootstrap_means, mean_sd, percentile_ci, seed_bootstrap_summary, seed_ttest

BUDGET_LABELS = tuple(budget_label(b) for b in BUDGETS)


def own_threshold_policies(
    sources: Mapping[str, Mapping[int, ScoreSource]], val: SplitOutcomes, test: SplitOutcomes
) -> dict[str, dict[int, Policy]]:
    """Each estimator's policy per seed at its own validation threshold."""
    out: dict[str, dict[int, Policy]] = {}
    for name, runs in sources.items():
        out[name] = {}
        for seed, source in runs.items():
            tau = threshold_on(source.load("val", val.qids), val)
            out[name][seed] = policy_at_threshold(name, "retrained", source.load("test", test.qids), tau, test)
    return out


def budget_served_by_seed(
    policies: Mapping[str, Mapping[int, Policy]], test: SplitOutcomes
) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    """Per-question served F1 at each exact budget, per estimator and seed."""
    return {name: {seed: budget_served(p, test) for seed, p in runs.items()} for name, runs in policies.items()}


def budget_aggregate(
    served: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]], reference: str, seeds: Sequence[int] = SEEDS
) -> dict[str, dict[str, float]]:
    """Table G.1: budget F1 mean / SD per estimator and seed-paired differences to ``reference``."""
    out: dict[str, dict[str, float]] = {}
    for budget in BUDGET_LABELS:
        f1 = {name: np.array([runs[s][budget].mean() for s in seeds]) for name, runs in served.items()}
        for name, values in f1.items():
            mean, sd = mean_sd(values)
            out[f"{name} {budget}"] = {"mean": mean, "sd": sd}
        for name in (n for n in served if n != reference):
            diffs = f1[name] - f1[reference]
            mean, sd = mean_sd(diffs)
            out[f"{name} - {reference} {budget}"] = {
                "mean": mean,
                "sd": sd,
                "p": seed_ttest(diffs)[1],
                "wins": int((diffs > 0).sum()),
            }
    return out


def own_threshold_aggregate(
    policies: Mapping[str, Mapping[int, Policy]], test: SplitOutcomes, reference: str, seeds: Sequence[int] = SEEDS
) -> dict[str, dict[str, float]]:
    """Own-threshold F1 / RR over seeds, the gap to Always RAG and seed-paired differences to ``reference``
    (the own-threshold comparisons of Appendix G.4)."""
    rag = float(test.rag.mean())
    f1 = {name: np.array([runs[s].metrics()["F1"] for s in seeds]) for name, runs in policies.items()}
    out: dict[str, dict[str, float]] = {}
    for name, values in f1.items():
        mean, sd = mean_sd(values)
        out[name] = {
            "F1_mean": mean,
            "F1_sd": sd,
            "minus_AlwaysRAG_mean": mean - rag,
            "RR_mean": float(np.mean([policies[name][s].metrics()["RR"] for s in seeds])),
        }
    for name in (n for n in policies if n != reference):
        diffs = f1[name] - f1[reference]
        mean, sd = mean_sd(diffs)
        out[f"{name} - {reference}"] = {
            "mean": mean,
            "sd": sd,
            "p": seed_ttest(diffs)[1],
            "wins": int((diffs > 0).sum()),
        }
    return out


class PooledGain(TypedDict):
    mean: float
    pooled_ci95: list[float]


class SeedGains(PooledGain):
    sd: float
    p_two_sided: float
    n_positive: int
    n_ci_includes_0: int


def _across_seeds(gains: np.ndarray, replicates: np.ndarray) -> SeedGains:
    mean, sd = mean_sd(gains)
    per_seed_ci = [percentile_ci(replicates[:, j]) for j in range(replicates.shape[1])]
    return {
        "mean": mean,
        "sd": sd,
        "p_two_sided": seed_ttest(gains)[1],
        "n_positive": int((gains > 0).sum()),
        "n_ci_includes_0": int(sum(lo <= 0 <= hi for lo, hi in per_seed_ci)),
        "pooled_ci95": percentile_ci(replicates.mean(axis=1)),
    }


def own_threshold_seed_cis(
    policies: Mapping[str, Mapping[int, Policy]],
    test: SplitOutcomes,
    name: str,
    reference: str,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, SeedGains]:
    """``name`` minus ``reference`` and minus Always RAG at own thresholds (Appendix G.4): seed statistics and CIs.

    Both comparisons and all seeds are bootstrapped together (bootstrap-count reducer); the pooled interval is the
    percentile interval of the replicate means averaged over seeds.
    """
    columns = []
    for seed in seeds:
        columns.append(policies[name][seed].served - policies[reference][seed].served)
        columns.append(policies[name][seed].served - test.rag)
    replicates = bootstrap_means(np.column_stack(columns), reducer="counts")
    out = {}
    for offset, label in ((0, f"minus {reference}"), (1, "minus Always RAG")):
        idx = list(range(offset, 2 * len(seeds), 2))
        gains = np.array([columns[j].mean() for j in idx])
        out[label] = _across_seeds(gains, replicates[:, idx])
    return out


def budget_seed_summary(
    served: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    name: str,
    reference: str,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, PooledGain]:
    """Seed-matched exact-budget differences ``name`` minus ``reference`` (Appendix G.4): the mean over seeds of the
    per-question differences and the pooled question-bootstrap CI of their seed mean (chunks of 500 questions)."""
    out: dict[str, PooledGain] = {}
    for budget in BUDGET_LABELS:
        diffs = {s: served[name][s][budget] - served[reference][s][budget] for s in seeds}
        summary = seed_bootstrap_summary(diffs, chunk=500, reducer="gather_rows")
        out[budget] = {"mean": summary.mean, "pooled_ci95": summary.pooled_ci95}
    return out
