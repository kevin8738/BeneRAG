"""Invocation rule, threshold selection and exact budgets (Section 3.3, Eq. (6); Section 4.1; Appendices C.2, D.1).

Invocation (Eq. (6)): retrieve iff score > tau. Threshold rule (Section 4.1, Appendix C.2): tau is the first
maximizer of validation U_call = F1 - 0.1 RR (Eq. (7)) over a candidate set and is frozen before testing. The
candidate sets are registered in ``CANDIDATE_RULES``:
  grid         0.02, 0.03, ..., 0.94 of Appendix C.2 (BeneRAG, F-B, F-C and Q-B in Tables 7 and D.1)
  linspace200  the 198 interior points of a 200-point grid over the validation-score range (SKR, Appendix D.3;
               Q-C and the confidence trigger, Table 7; the linspace Q-B threshold of the Table D.1 caption)
  midpoints    midpoints between distinct validation scores (validation-selected agreement trigger, Appendix D.2)

Exact budgets (Section 4.1, Appendix D.1): retrieve for the top round(r N) questions by score; ties are broken
without outcome labels by one uniform draw per question from a fresh ``default_rng(42)`` per score vector, drawn once
per budget in the order 30%, 50%, 70%.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from benerag.io import read_scores, read_table
from benerag.metrics import UTILITY_ALPHA, u_call
from benerag.router.frame import read_split

UCALL_GRID = np.arange(0.02, 0.95, 0.01)
BUDGETS = (0.3, 0.5, 0.7)
TIE_SEED = 42


def _grid(_: np.ndarray) -> np.ndarray:
    return UCALL_GRID


def _linspace200(scores: np.ndarray) -> np.ndarray:
    return np.linspace(float(np.min(scores)), float(np.max(scores)), 200)[1:-1]


def _midpoints(scores: np.ndarray) -> np.ndarray:
    values = np.unique(scores)
    return (values[:-1] + values[1:]) / 2.0


CANDIDATE_RULES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "grid": _grid,
    "linspace200": _linspace200,
    "midpoints": _midpoints,
}


def invoke(scores: ArrayLike, tau: float) -> np.ndarray:
    """Retrieval decisions r(q) = 1[b(q) > tau] (Eq. (6))."""
    return np.asarray(scores, dtype=float) > tau


def threshold_candidates(val_scores: ArrayLike, rule: str = "grid") -> np.ndarray:
    """Candidate thresholds of a registered rule for the given validation scores."""
    return CANDIDATE_RULES[rule](np.asarray(val_scores, dtype=float))


def threshold_objective(val_scores: ArrayLike, llm_f1: ArrayLike, rag_f1: ArrayLike, candidates: ArrayLike,
                        alpha: float = UTILITY_ALPHA) -> list[float]:
    """Validation U_call = F1 - alpha * RR (Eq. (7)) of the policy score > t for every candidate t."""
    scores = np.asarray(val_scores, dtype=float)
    y0, y1 = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    return [u_call(float(np.where(scores > t, y1, y0).mean()), float((scores > t).mean()), alpha) for t in candidates]


def select_threshold(val_scores: ArrayLike, llm_f1: ArrayLike, rag_f1: ArrayLike, rule: str = "grid",
                     alpha: float = UTILITY_ALPHA, candidates: ArrayLike | None = None) -> float:
    """Threshold rule of Appendix C.2: the first candidate that maximizes validation U_call (alpha = 0 maximizes F1).

    ``candidates`` overrides the registered ``rule``.
    """
    cands = threshold_candidates(val_scores, rule) if candidates is None else np.asarray(candidates, dtype=float)
    objective = threshold_objective(val_scores, llm_f1, rag_f1, cands, alpha)
    return float(cands[int(np.argmax(objective))])


def rounded_threshold(val_scores: ArrayLike, llm_f1: ArrayLike, rag_f1: ArrayLike, digits: int = 2) -> float:
    """Grid threshold rounded to ``digits`` decimals before deciding (fixed operating points of the execution
    benchmark, Table 16; the grid floats and their rounded values give the same decisions on the reported score
    files)."""
    return round(select_threshold(val_scores, llm_f1, rag_f1, rule="grid", alpha=UTILITY_ALPHA), digits)


def source_threshold(frame_path: str | Path, split_path: str | Path, val_scores_path: str | Path,
                     column: str = "score") -> float:
    """Threshold rule of Appendix C.2 on the source validation questions, in the order of the canonical split file
    (the source-selected tau kept frozen in the transfer experiments of Section 4.4)."""
    val_qids = [qid for qid, part in read_split(split_path).items() if part == "val"]
    frame = read_table(frame_path, columns=["qid", "split", "llm_f1", "rag_f1"])
    val = frame[frame["split"] == "val"].set_index("qid").reindex(val_qids)
    if val["llm_f1"].isna().any():
        raise ValueError(f"{frame_path}: frame misses {int(val['llm_f1'].isna().sum())} validation qids")
    return select_threshold(read_scores(val_scores_path, val_qids, column), val["llm_f1"], val["rag_f1"])


def router_threshold(tau: float | None, frame_path: str | Path, split_path: str | Path,
                     val_scores_path: str | Path, column: str = "score") -> float:
    """``tau`` when given, else the threshold rule on the source validation scores (``source_threshold``)."""
    return tau if tau is not None else source_threshold(frame_path, split_path, val_scores_path, column)


def rate_matched_threshold(val_scores: ArrayLike, target_rr: float, candidates: ArrayLike | None = None) -> float:
    """Validation RR-matched threshold (Section 4.1, Appendix D.1): the first grid threshold whose validation
    retrieval rate is closest to ``target_rr``."""
    scores = np.asarray(val_scores, dtype=float)
    cands = UCALL_GRID if candidates is None else np.asarray(candidates, dtype=float)
    rates = np.array([(scores > t).mean() for t in cands])
    return float(cands[int(np.argmin(np.abs(rates - target_rr)))])


def budget_label(budget: float) -> str:
    """Display label of a budget, e.g. 0.3 -> '30%'."""
    return f"{round(budget * 100)}%"


def _budget_mask(scores: np.ndarray, budget: float, ties: np.ndarray) -> np.ndarray:
    order = np.lexsort((ties, -scores))
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:round(budget * len(scores))]] = True
    return mask


def single_budget_mask(scores: ArrayLike, budget: float, seed: int = TIE_SEED) -> np.ndarray:
    """Standalone draw used by Table 18 and the matched-count control in Appendix I.1."""
    values = np.asarray(scores, dtype=float)
    return _budget_mask(values, budget, np.random.default_rng(seed).random(len(values)))


def exact_budget_masks(scores: ArrayLike, budgets: Sequence[float] = BUDGETS,
                       seed: int = TIE_SEED) -> dict[float, np.ndarray]:
    """Select top round(b N) questions. Standard budgets keep their Appendix D.1 draw even when
    filtered or reordered. Custom budgets consume a separate stream in the supplied order.
    """
    values = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    # Draw even for omitted budgets so a 50% comparison always uses the second draw.
    draws = {}
    for budget in BUDGETS:
        ties = rng.random(len(values))
        if budget in budgets:
            draws[budget] = ties
    custom = np.random.default_rng(seed)
    return {b: _budget_mask(values, b, draws[b] if b in draws else custom.random(len(values))) for b in budgets}


def exact_budget_f1(scores: ArrayLike, llm_f1: ArrayLike, rag_f1: ArrayLike, budgets: Sequence[float] = BUDGETS,
                    seed: int = TIE_SEED) -> dict[float, float]:
    """Mean served F1 at each exact budget (Table 8)."""
    llm, rag = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    return {b: float(np.where(m, rag, llm).mean()) for b, m in exact_budget_masks(scores, budgets, seed).items()}
