"""Question-conditioned observation controls (Appendix F.2): input swaps and question-score-matched deciles.

The router text of each canonical test question is split into its question line and its answer block (the sampled
answers and the confidence, starting at "Sample 1:"). Questions are paired by a single-cycle derangement within
each dataset (datasets in sorted order, one ``default_rng(42)``), and the frozen router rescores

  (a) the original text,
  (b) the own question with the partner's answer block, and
  (c) the partner's question with the own answer block,

all evaluated against the own question's benefit label, together with the answer-block decrement (a) - (b). The
question-matched comparison pools Mann-Whitney statistics within the ten deciles of the question-only Q-B score, for
the router and for Q-B. CIs: question bootstrap with shared replicates (B = 10,000, ``default_rng(42)``, 100
replicates per draw), percentile 95%.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TypedDict

import numpy as np

from benerag.metrics import weighted_mann_whitney
from benerag.stats import BOOTSTRAP_CHUNK, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, bootstrap_index_blocks, percentile_ci

ANSWER_START = "\nSample 1: "
N_DECILES = 10
SWAP_SCORES = ("original", "answer_swapped", "question_swapped")


def split_observations(texts: Sequence[str]) -> tuple[list[str], list[str], bool]:
    """Question part and answer block of each text, and whether every text splits cleanly into exactly these two."""
    ok = all(t.startswith("Question: ") and t.count(ANSWER_START) == 1 for t in texts)
    questions = [t[: t.index(ANSWER_START)] if ANSWER_START in t else "" for t in texts]
    blocks = [t[t.index(ANSWER_START) :] if ANSWER_START in t else "" for t in texts]
    ok = ok and all(q + b == t for q, b, t in zip(questions, blocks, texts, strict=True))
    return questions, blocks, bool(ok)


def within_dataset_derangement(datasets: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[np.ndarray, bool]:
    """Partner index of every row: a single cycle over a random permutation within each dataset."""
    rng = np.random.default_rng(seed)
    partner = np.full(len(datasets), -1, dtype=int)
    for ds in sorted(set(datasets)):
        idx = np.flatnonzero(datasets == ds)
        perm = rng.permutation(len(idx))
        partner[idx[perm]] = idx[np.roll(perm, -1)]
    ok = bool(
        (partner >= 0).all() and (partner != np.arange(len(datasets))).all() and (datasets[partner] == datasets).all()
    )
    return partner, ok


def swapped_texts(texts: Sequence[str], partner: np.ndarray) -> tuple[list[str], list[str]]:
    """(b) own question + partner's answer block and (c) partner's question + own answer block."""
    questions, blocks, ok = split_observations(texts)
    if not ok:
        raise ValueError("router texts do not split into a question line and one answer block")
    n = len(texts)
    return (
        [questions[i] + blocks[partner[i]] for i in range(n)],
        [questions[partner[i]] + blocks[i] for i in range(n)],
    )


def question_score_deciles(question_only: np.ndarray) -> list[np.ndarray]:
    """Row indices of the ten deciles of the question-only score (cut points from the full sample)."""
    cut = np.quantile(question_only, np.arange(0.1, 1.0, 0.1))
    decile = np.searchsorted(cut, question_only, side="right")
    return [np.flatnonzero(decile == d) for d in range(N_DECILES)]


def swap_statistics(
    counts: np.ndarray,
    labels: np.ndarray,
    router: np.ndarray,
    question_only: np.ndarray,
    swaps: Mapping[str, np.ndarray],
    deciles: Sequence[np.ndarray],
) -> dict[str, np.ndarray]:
    """Within-decile AUROCs of the router and of Q-B, the AUROC of every swap input and the answer-block decrement
    (a) - (b), per count row."""
    u_router = u_question = pairs = 0.0
    for cols in deciles:
        a, p = weighted_mann_whitney(router[cols], labels[cols], counts[:, cols])
        b, _ = weighted_mann_whitney(question_only[cols], labels[cols], counts[:, cols])
        u_router, u_question, pairs = u_router + a, u_question + b, pairs + p
    out = {"within_decile_router": u_router / pairs, "within_decile_question_only": u_question / pairs}
    for name in SWAP_SCORES:
        u, p = weighted_mann_whitney(swaps[name], labels, counts)
        out[name] = u / p
    out["original_minus_answer_swapped"] = out["original"] - out["answer_swapped"]
    return out


def count_blocks(n: int, n_boot: int = BOOTSTRAP_REPLICATES) -> Iterator[np.ndarray]:
    """Bootstrap count matrices (replicates x n, float) of the shared question-resampling stream."""
    for idx in bootstrap_index_blocks(n, n_boot, BOOTSTRAP_SEED, BOOTSTRAP_CHUNK):
        counts = np.empty((idx.shape[0], n))
        for r in range(idx.shape[0]):
            counts[r] = np.bincount(idx[r], minlength=n)
        yield counts


class SwapEstimate(TypedDict):
    point: float
    ci95: list[float]


def input_swap_analysis(
    labels: np.ndarray,
    router: np.ndarray,
    question_only: np.ndarray,
    swaps: Mapping[str, np.ndarray],
    n_boot: int = BOOTSTRAP_REPLICATES,
) -> dict[str, SwapEstimate]:
    """Point estimate and 95% CI of every swap / within-decile statistic.

    ``router`` is the stored test score of the router (used for the within-decile comparison); ``swaps`` holds its
    rescored original, answer-swapped and question-swapped scores.
    """
    labels = np.asarray(labels, int)
    deciles = question_score_deciles(question_only)
    n = len(labels)
    point = {
        k: float(v[0])
        for k, v in swap_statistics(np.ones((1, n)), labels, router, question_only, swaps, deciles).items()
    }
    draws: dict[str, list] = {k: [] for k in point}
    for counts in count_blocks(n, n_boot):
        for k, v in swap_statistics(counts, labels, router, question_only, swaps, deciles).items():
            draws[k].append(v)
    return {k: {"point": point[k], "ci95": percentile_ci(np.concatenate(draws[k]))} for k in point}
