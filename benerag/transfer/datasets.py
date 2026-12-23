"""Frozen-router transfer to unseen QA datasets (Table 2 transfer rows; Table H.3; Appendix H.7).

On TriviaQA, Natural Questions and MuSiQue-Ans the source routers keep their source-validation thresholds (BeneRAG
0.57, unweighted F-B 0.21, F-C 0.46); no target label is used. Branch outcomes come from the source generator's own
no-retrieval and retrieval answers on each dataset's query-specific pools. Differences carry 95% paired
question-bootstrap CIs (B = 10,000, ``default_rng(42)``, one fresh stream per difference).

Reported population (TriviaQA: the questions outside its 2,000-question development subset, which was used to select
the training loss; NQ and MuSiQue-Ans: all questions):
  BeneRAG         F1, RR, benefit AUROC, Delta U_call vs Always LLM, F1 minus Always RAG / Always LLM
                  (Table 2, Table H.3, Appendix H.7)
  F-C             F1 and RR at its source threshold and BeneRAG minus F-C there (Appendix H.7, controls paragraph)
  F-B, F-C        BeneRAG minus F-B / F-C at exact 30 / 50 / 70% budgets (Appendix H.7, controls paragraph)
Exclusion check (TriviaQA development subset and all TriviaQA questions): BeneRAG minus Always RAG (Appendix H.7).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from benerag.labels import benefit_label
from benerag.metrics import UTILITY_ALPHA, benefit_auroc
from benerag.policy import invoke
from benerag.stats import paired_bootstrap_ci
from benerag.transfer.budgets import budget_differences, ci_counts

DATASETS = ("triviaqa", "nq", "musique")
DATASET_LABELS = {"triviaqa": "TriviaQA", "nq": "NQ", "musique": "MuSiQue-Ans"}
# Router label -> score-file column (seed-42 source routers).
ROUTER_COLUMNS = {"BeneRAG": "benerag", "F-B": "fb", "F-C": "fc"}
PRIMARY = "BeneRAG"
CONTROLS = ("F-B", "F-C")
FROZEN_CONTROL = "F-C"
REPORTED_SUBSET = {"triviaqa": "heldout", "nq": "all", "musique": "all"}
EXCLUSION_CHECK = ("development", "all")


def paired_difference(diff: ArrayLike) -> dict[str, object]:
    """Mean of a per-question difference and its 95% bootstrap CI."""
    return paired_bootstrap_ci({"d": diff})["d"]


def subset_masks(qids: Sequence[str], development_qids: set[str]) -> dict[str, np.ndarray]:
    """Row masks of the held-out questions, the development subset and all questions."""
    in_development = np.array([q in development_qids for q in qids], dtype=bool)
    return {"heldout": ~in_development, "development": in_development, "all": np.ones(len(qids), dtype=bool)}


def evaluate_population(
    llm_f1: ArrayLike,
    rag_f1: ArrayLike,
    scores: Mapping[str, ArrayLike],
    taus: Mapping[str, float],
    alpha: float = UTILITY_ALPHA,
) -> dict[str, object]:
    """All dataset-transfer quantities of a reported population."""
    llm, rag = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    out: dict[str, object] = {"n": len(llm), "Always LLM": float(llm.mean()), "Always RAG": float(rag.mean())}
    use = {name: invoke(scores[name], taus[name]) for name in (PRIMARY, FROZEN_CONTROL)}
    served = {name: np.where(decisions, rag, llm) for name, decisions in use.items()}
    for name in use:
        out[name] = {"F1": float(served[name].mean()), "RR": float(use[name].mean())}
    out[PRIMARY].update(
        {
            "AUROC_benefit": benefit_auroc(benefit_label(llm, rag), scores[PRIMARY]),
            "dU_vs_LLM": float((served[PRIMARY] - alpha * use[PRIMARY]).mean() - llm.mean()),
            "vs_RAG": paired_difference(served[PRIMARY] - rag),
            "vs_LLM": paired_difference(served[PRIMARY] - llm),
        }
    )
    out[f"{PRIMARY} minus {FROZEN_CONTROL}"] = paired_difference(served[PRIMARY] - served[FROZEN_CONTROL])
    for other in CONTROLS:
        diffs = budget_differences(llm, rag, scores[PRIMARY], scores[other])
        out[f"budget {PRIMARY} minus {other}"] = {label: paired_difference(diff) for label, diff in diffs.items()}
    return out


def exclusion_check(llm_f1: ArrayLike, rag_f1: ArrayLike, scores: ArrayLike, tau: float) -> dict[str, object]:
    """Question count and BeneRAG minus Always RAG of a TriviaQA population outside the reported one."""
    llm, rag = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    return {"n": len(llm), "vs_RAG": paired_difference(np.where(invoke(scores, tau), rag, llm) - rag)}


def evaluate_dataset(
    dataset: str,
    frame: pd.DataFrame,
    scores: Mapping[str, ArrayLike],
    taus: Mapping[str, float],
    development_qids: set[str],
) -> dict[str, dict[str, object]]:
    """The reported population of a dataset frame and, for TriviaQA, the exclusion check (scores in frame order)."""
    llm, rag = frame["llm_f1"].to_numpy(float), frame["rag_f1"].to_numpy(float)
    full = {name: np.asarray(scores[name], dtype=float) for name in ROUTER_COLUMNS}
    masks = subset_masks(frame["qid"].tolist(), development_qids)
    reported = masks[REPORTED_SUBSET[dataset]]
    out = {
        REPORTED_SUBSET[dataset]: evaluate_population(
            llm[reported], rag[reported], {k: v[reported] for k, v in full.items()}, taus
        )
    }
    if dataset == "triviaqa":
        out.update(
            {
                sub: exclusion_check(llm[masks[sub]], rag[masks[sub]], full[PRIMARY][masks[sub]], taus[PRIMARY])
                for sub in EXCLUSION_CHECK
            }
        )
    return out


def table_rows(results: Mapping[str, Mapping[str, Mapping[str, object]]]) -> list[dict[str, object]]:
    """Dataset-level rows of the main dataset table: n, Always LLM, Always RAG, BeneRAG F1 and RR."""
    rows = []
    for dataset in DATASETS:
        r = results[dataset][REPORTED_SUBSET[dataset]]
        rows.append(
            {
                "dataset": DATASET_LABELS[dataset],
                "n": r["n"],
                "Always LLM": r["Always LLM"],
                "Always RAG": r["Always RAG"],
                "BeneRAG": r[PRIMARY]["F1"],
                "RR": r[PRIMARY]["RR"],
            }
        )
    return rows


def budget_counts(results: Mapping[str, Mapping[str, Mapping[str, object]]], other: str) -> dict[str, int]:
    """Over the reported populations and the three budgets: BeneRAG ahead in point estimate, CI above / below zero."""
    key = f"budget {PRIMARY} minus {other}"
    return ci_counts(cell for d in DATASETS for cell in results[d][REPORTED_SUBSET[d]][key].values())
