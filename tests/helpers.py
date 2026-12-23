"""Small synthetic inputs shared by the evaluation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def toy_frame(n_val: int = 40, n_test: int = 30, seed: int = 0) -> pd.DataFrame:
    """Router-frame-like table with validation and test rows of the three source datasets."""
    rng = np.random.default_rng(seed)
    n = n_val + n_test
    llm = rng.choice([0.0, 0.5, 1.0], n)
    rag = rng.choice([0.0, 0.5, 1.0], n)
    return pd.DataFrame(
        {
            "qid": [f"q{i}" for i in range(n)],
            "dataset": rng.choice(["squad_v1", "hotpot_qa", "adversarial_qa"], n),
            "split": ["val"] * n_val + ["test"] * n_test,
            "llm_f1": llm,
            "rag_f1": rag,
            "llm_em": (llm == 1.0) * 1.0,
            "rag_em": (rag == 1.0) * 1.0,
            "y_benefit": (rag - llm > 0.05).astype(int),
            "n_unique_answers": rng.integers(1, 4, n),
            "self_confidence_score": rng.random(n),
        }
    )


def write_run(directory, stem: str, frame: pd.DataFrame, scores: np.ndarray) -> None:
    """Score files ``<stem>_val.csv`` / ``<stem>_test.csv`` of one router run."""
    for part in ("val", "test"):
        m = frame["split"].eq(part).to_numpy()
        pd.DataFrame({"qid": frame["qid"][m], "score": scores[m]}).to_csv(directory / f"{stem}_{part}.csv", index=False)
