"""Generator-transfer targets (Section 4.4; Table 4; Appendix H.1): question sets and generator inputs.

``test`` is every canonical test question in canonical-split order; ``train_10k`` and ``val_2k`` are seed-42 draws
(``default_rng(42).choice(len(population), n, replace=False)``, a fresh generator per set) from the canonical train
and validation questions in canonical-split order, kept in draw order. Every input row carries the canonical 1:5
distractor context of its question (Appendix B.1). Only the test observations enter the paper; the open-weight targets
generate the three sets in this order with one process seed per shard, so the test rows' sampled outputs (and the
batch composition of the last test rows of a shard) depend on the full input file, which is why it keeps all three.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd

SET_SEED = 42
DRAWN_SETS = {"train_10k": ("train", 10_000), "val_2k": ("val", 2_000)}
SET_ORDER = ("test", "train_10k", "val_2k")


def question_sets(split: pd.DataFrame) -> dict[str, list[str]]:
    """Question ids of the target sets (``split`` has ``qid`` and ``split`` in canonical order)."""
    sets = {"test": split.loc[split["split"].eq("test"), "qid"].tolist()}
    for name, (part, n) in DRAWN_SETS.items():
        population = split.loc[split["split"].eq(part), "qid"].tolist()
        drawn = np.random.default_rng(SET_SEED).choice(len(population), size=n, replace=False)
        sets[name] = [population[i] for i in drawn]
    return sets


def input_rows(sets: Mapping[str, list[str]], corpus: pd.DataFrame, contexts: Mapping[str, str]) -> Iterator[dict]:
    """Generator input rows (``qid``, ``set``, ``dataset``, ``question``, ``context``) set by set; ``corpus`` is
    the source question table."""
    table = corpus.drop_duplicates("qid").set_index("qid")
    for name in SET_ORDER:
        for qid in sets[name]:
            yield {
                "qid": qid,
                "set": name,
                "dataset": table.at[qid, "dataset"],
                "question": table.at[qid, "question"],
                "context": contexts[qid],
            }
