"""Normalization sensitivity (Table 10 / Appendix E.3) and the greedy-answer substitution control (Appendix A.4).

Normalization: the cached no-retrieval answer (normalized majority of samples 1-3) and the retrieval answer are
rescored with the official SQuAD normalization (articles removed); benefit labels are recomputed and the router
decisions stay fixed. Greedy substitution: one greedy no-retrieval answer replaces the majority answer, again with
the decisions fixed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import pandas as pd

from benerag.labels import BENEFIT_EPS
from benerag.router.frame import SOURCE_DATASETS
from benerag.text import majority_answer, normalize_answer, normalize_answer_squad, parse_gold_answers, token_f1

K_SAMPLES = 3
RESCORE_TOLERANCE = 1e-6


def scoring_aliases(gold: object) -> list[str]:
    """Non-empty reference aliases as strings; a question without one is scored against the empty string."""
    return [str(g) for g in parse_gold_answers(gold) if str(g).strip()] or [""]


def majority_of_first(llm_answers: str, k: int = K_SAMPLES) -> str:
    """Normalized majority answer of the first k samples of a JSON list of sampled answers."""
    return majority_answer([str(x) for x in json.loads(llm_answers)[:k]])


def rescore(answers: Sequence[str], golds: Sequence[list[str]], normalize) -> np.ndarray:
    """Token F1 of each answer against its aliases under the given normalization."""
    return np.array([token_f1(a, g, normalize) for a, g in zip(answers, golds, strict=True)])


class NormalizationResult(TypedDict):
    n: int
    label_flip_rate: float
    n_flipped: int
    rescoring_max_deviation: tuple[float, float]
    canonical: dict[str, float]
    official: dict[str, float]
    per_dataset: dict[str, dict[str, float]]


def normalization_sensitivity(
    test: pd.DataFrame, branches: pd.DataFrame, decisions: np.ndarray, margin: float = BENEFIT_EPS
) -> NormalizationResult:
    """Label-flip rate and F1 of the fixed policy and Always RAG under both normalizations (Table 10) and the
    official-normalization F1 per dataset (Appendix E.3).

    ``branches`` holds ``llm_answers``, ``rag_answer`` and ``gold_answers`` in the order of ``test``. The canonical
    rescoring must reproduce the frame's llm_f1 / rag_f1 (max |diff| < 1e-6).
    """
    golds = [scoring_aliases(g) for g in branches["gold_answers"]]
    llm_text = [majority_of_first(x) for x in branches["llm_answers"]]
    rag_text = branches["rag_answer"].astype(str).tolist()
    can_l, can_r = rescore(llm_text, golds, normalize_answer), rescore(rag_text, golds, normalize_answer)
    deviation = (
        float(np.abs(can_l - test["llm_f1"].to_numpy()).max()),
        float(np.abs(can_r - test["rag_f1"].to_numpy()).max()),
    )
    if max(deviation) >= RESCORE_TOLERANCE:
        raise ValueError(f"canonical rescoring differs from the frame outcomes: {deviation}")
    off_l, off_r = rescore(llm_text, golds, normalize_answer_squad), rescore(rag_text, golds, normalize_answer_squad)
    z_can, z_off = can_r - can_l > margin, off_r - off_l > margin
    datasets = test["dataset"].to_numpy()

    def scores(served: np.ndarray, rag: np.ndarray) -> dict[str, float]:
        baseline = float(rag.mean())
        policy = float(served.mean())
        return {"Always RAG": baseline, "BeneRAG": policy, "BeneRAG - Always RAG": policy - baseline}

    served_official = np.where(decisions, off_r, off_l)
    return {
        "n": len(test),
        "label_flip_rate": float((z_can != z_off).mean()),
        "n_flipped": int((z_can != z_off).sum()),
        "rescoring_max_deviation": deviation,
        "canonical": scores(np.where(decisions, can_r, can_l), can_r),
        "official": scores(served_official, off_r),
        "per_dataset": {
            ds: {"Always RAG official": float(off_r[m].mean()), "BeneRAG official": float(served_official[m].mean())}
            for ds in SOURCE_DATASETS
            for m in [datasets == ds]
        },
    }


def greedy_substitution(
    test: pd.DataFrame,
    gold: Sequence[object],
    greedy_answers: Mapping[str, str],
    decisions: np.ndarray,
    margin: float = BENEFIT_EPS,
) -> dict[str, object]:
    """Label-change rate, benefit correlation and the F1 of the fixed policy, Always RAG and Always LLM when one greedy
    answer replaces the majority answer (values rounded to 4 decimals as reported)."""
    greedy_f1 = np.array(
        [token_f1(greedy_answers[q], parse_gold_answers(g)) for q, g in zip(test["qid"], gold, strict=True)]
    )
    rag, llm = test["rag_f1"].to_numpy(float), test["llm_f1"].to_numpy(float)
    z_can, z_greedy = rag - llm > margin, rag - greedy_f1 > margin
    return {
        "n": len(test),
        "label_change_rate": round(float((z_can != z_greedy).mean()), 4),
        "pearson_benefit": round(float(np.corrcoef(rag - llm, rag - greedy_f1)[0, 1]), 4),
        "f1_benerag": round(float(np.where(decisions, rag, greedy_f1).mean()), 4),
        "f1_always_rag": round(float(rag.mean()), 4),
        "f1_always_llm": round(float(greedy_f1.mean()), 4),
    }
