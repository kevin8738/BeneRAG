"""Source-domain rows of Table 2 (Section 4.4): per-dataset size, Always LLM / Always RAG F1 and the F1 and RR of
one frozen pooled-threshold policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from benerag.router.frame import DATASET_LABELS, SOURCE_DATASETS


def dataset_rows(test: pd.DataFrame, decisions: np.ndarray) -> dict[str, dict[str, float]]:
    """n, Always LLM F1, Always RAG F1, policy F1 and policy RR for each source dataset."""
    llm, rag = test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float)
    served = np.where(decisions, rag, llm)
    rows = {}
    for ds in SOURCE_DATASETS:
        mask = (test["dataset"] == ds).to_numpy()
        rows[DATASET_LABELS[ds]] = {"n": int(mask.sum()), "Always LLM": float(llm[mask].mean()),
                                    "Always RAG": float(rag[mask].mean()), "BeneRAG": float(served[mask].mean()),
                                    "RR": float(decisions[mask].mean())}
    return rows
