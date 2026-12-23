"""Repeated no-retrieval generation of Appendix F.2 (Table 12, Table F.1): 3,500 test questions x 5 repetitions.

The base set is the 1,000 test questions of Table 12, stratified by dataset; the extension is the remaining 9,000
test questions in a seed-20261109 permutation, cut into 500-question blocks that are generated until at least 300
questions (base set plus extension) have a benefit label that varies across repetitions. Each repetition draws K = 3
samples and a greedy confidence on its first sample with the source decoding; the retrieval answer of a question stays
fixed. Every (block, repetition) pass is seeded: ``1000 + rep`` for the base set, ``20000 + 100 * block + rep`` for
extension blocks, and passes are generated in batches of 64 questions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from benerag.labels import BENEFIT_EPS

BASE_SIZE = 1000
BASE_SEED = 42
EXTENSION_SEED = 20261109
BLOCK_SIZE = 500
REPETITIONS = 5
TARGET_VARYING = 300
K_SAMPLES = 3
BATCH_SIZE = 64
BASE_BLOCK = -1


def base_questions(test: pd.DataFrame, n: int = BASE_SIZE, seed: int = BASE_SEED) -> list[str]:
    """Dataset-stratified sample of ``n`` test qids (``test`` has ``qid``, ``dataset`` in canonical order).

    Each dataset contributes ``round(n * share)`` questions drawn by a permutation, and the union is permuted again;
    one ``default_rng(seed)`` stream serves all draws (datasets in sorted order).
    """
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))[:int(round(n * len(g) / len(test)))]]
             for _, g in test.groupby("dataset")]
    sample = pd.concat(parts)
    return sample.iloc[rng.permutation(len(sample))]["qid"].astype(str).tolist()[:n]


def extension_order(test_qids: Sequence[str], base: Sequence[str], seed: int = EXTENSION_SEED) -> list[str]:
    """Remaining test qids (sorted) in seed-20261109 permuted order."""
    rest = sorted(set(test_qids) - set(base))
    return [rest[i] for i in np.random.default_rng(seed).permutation(len(rest))]


def block_plan(base: Sequence[str], extension: Sequence[str],
               block_size: int = BLOCK_SIZE) -> list[tuple[int, list[str]]]:
    """[(block, qids)]: block -1 is the base set, then extension blocks in order."""
    return [(BASE_BLOCK, list(base))] + [
        (b, list(extension[i:i + block_size])) for b, i in enumerate(range(0, len(extension), block_size))]


def pass_seed(block: int, rep: int) -> int:
    """Seed of one (block, repetition) pass."""
    return 1000 + rep if block < 0 else 20000 + 100 * block + rep


def label_varying(records: Sequence[Mapping], qids: Sequence[str], rag_f1: Mapping[str, float],
                  reps: int = REPETITIONS, eps: float = BENEFIT_EPS) -> int:
    """Questions whose benefit label z_ben = 1[rag_f1 - llm_f1 > eps] (Eq. (3)) is not constant over the repetitions."""
    by_qid: dict[str, dict[int, float]] = {}
    wanted = set(qids)
    for record in records:
        if record["qid"] in wanted:
            by_qid.setdefault(record["qid"], {})[record["rep"]] = record["llm_f1"]
    count = 0
    for qid in qids:
        labels = rag_f1[qid] - np.array([by_qid[qid][r] for r in range(reps)]) > eps
        count += int(labels.min() != labels.max())
    return count


def should_stop(block: int, cumulative: int, target: int = TARGET_VARYING) -> bool:
    """Stopping rule: after an extension block once the cumulative count reaches the target."""
    return block >= 0 and cumulative >= target
