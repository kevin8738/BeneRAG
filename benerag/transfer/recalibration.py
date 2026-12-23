"""Threshold recalibration on target labels (Table 18; Table H.2; Appendix H.2, H.6).

The 10,000 target questions are split 50 times at random (permutations from ``default_rng(42)``) into 2,000
calibration and 8,000 evaluation questions. On each split a threshold is re-selected on the calibration questions
and the policy is evaluated on the evaluation questions against their Always RAG F1; results are averaged over the
50 splits. Rules of Table H.2:

  frozen            the source threshold, unchanged
  U_call            first grid threshold maximizing calibration U_call = F1 - 0.1 RR (Eq. (7))
  F1 preservation   lowest calibration RR whose calibration F1 reaches the calibration Always RAG F1 (first such
                    grid threshold; retrieve always when none does)

``recalibration_rules`` (grid 0.02..0.94, all three rules) gives Table H.2 and the Appendix H.6 text;
``calibration_study`` (grid 0.02..0.97, U_call rule and frozen threshold, plus the question-only comparison at
exactly 50% retrieval) gives Table 18 and the Appendix H.2 text. Both draw the same 50 permutations, so their U_call
cells coincide whenever the selected threshold is below 0.95.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from benerag.metrics import UTILITY_ALPHA
from benerag.policy import UCALL_GRID, select_threshold, single_budget_mask

N_CALIBRATION = 2000
N_SPLITS = 50
SPLIT_SEED = 42
STUDY_GRID = np.arange(0.02, 0.98, 0.01)
MATCHED_BUDGET = 0.5
PARITY_TOLERANCE = 1e-12


def calibration_splits(n: int, n_splits: int = N_SPLITS, seed: int = SPLIT_SEED) -> list[np.ndarray]:
    """Random permutations of the question indices; the first ``N_CALIBRATION`` of each are the calibration set."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(n_splits)]


def _grid_curves(
    llm: np.ndarray, rag: np.ndarray, score: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    above = score[:, None] > grid[None, :]
    return np.where(above, rag[:, None], llm[:, None]).mean(0), above.mean(0)


def _utility_tau(f1: np.ndarray, rr: np.ndarray, grid: np.ndarray, alpha: float) -> float:
    return float(grid[int(np.argmax(f1 - alpha * rr))])


def _preservation_tau(f1: np.ndarray, rr: np.ndarray, rag_mean: float, grid: np.ndarray) -> float | None:
    reaching = np.flatnonzero(f1 >= rag_mean - PARITY_TOLERANCE)
    if not len(reaching):
        return None
    lowest = rr[reaching].min()
    return float(grid[reaching[rr[reaching] == lowest][0]])


def recalibration_rules(
    llm_f1: ArrayLike,
    rag_f1: ArrayLike,
    scores: ArrayLike,
    splits: Sequence[np.ndarray],
    tau: float,
    n_cal: int = N_CALIBRATION,
    grid: np.ndarray = UCALL_GRID,
    alpha: float = UTILITY_ALPHA,
) -> pd.DataFrame:
    """Per-split Delta F1 vs Always RAG and RR on the evaluation questions under the frozen, U_call and
    F1-preservation rules (columns split, rule, dF1, RR)."""
    llm, rag, score = (np.asarray(v, dtype=float) for v in (llm_f1, rag_f1, scores))
    rows = []
    for index, perm in enumerate(splits):
        cal, ev = perm[:n_cal], perm[n_cal:]
        f1, rr = _grid_curves(llm[cal], rag[cal], score[cal], grid)
        tau_u = _utility_tau(f1, rr, grid, alpha)
        tau_p = _preservation_tau(f1, rr, rag[cal].mean(), grid)
        held_out = score[ev]
        decisions = {
            "frozen": held_out > tau,
            "U_call": held_out > tau_u,
            "F1 preservation": np.ones(len(ev), bool) if tau_p is None else held_out > tau_p,
        }
        for rule, use in decisions.items():
            d_f1 = float(np.where(use, rag[ev], llm[ev]).mean()) - float(rag[ev].mean())
            rows.append({"split": index, "rule": rule, "dF1": d_f1, "RR": float(use.mean())})
    return pd.DataFrame(rows)


def summarize_rules(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean Delta F1 and mean RR over the splits per rule (the cells of Table H.2)."""
    return {
        str(rule): {
            "dF1_mean": float(group["dF1"].to_numpy(float).mean()),
            "RR_mean": float(group["RR"].to_numpy(float).mean()),
        }
        for rule, group in rows.groupby("rule", sort=True)
    }


def matched_budget_f1(scores: ArrayLike, llm_f1: ArrayLike, rag_f1: ArrayLike, budget: float = MATCHED_BUDGET) -> float:
    """Table 18 uses a standalone draw, distinct from the three-budget comparison in Appendix H.6."""
    mask = single_budget_mask(scores, budget)
    return float(np.where(mask, np.asarray(rag_f1, dtype=float), np.asarray(llm_f1, dtype=float)).mean())


def calibration_study(
    router_scores: ArrayLike,
    question_scores: ArrayLike,
    llm_f1: ArrayLike,
    rag_f1: ArrayLike,
    tau_source: float,
    n_cal: int = N_CALIBRATION,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
    grid: np.ndarray = STUDY_GRID,
    alpha: float = UTILITY_ALPHA,
) -> dict[str, float]:
    """Table 18: question-only vs observation router at exactly 50% retrieval (panel (a)), and U_call recalibration
    on ``n_cal`` labels (panel (b)).

    Returns unrounded means over the splits of the recalibrated policy's F1, RR, Delta F1 and Delta U_call, of the
    frozen threshold's Delta F1 and Delta U_call on the same evaluation questions (``fix_*``), and their differences
    (Appendix H.2 text).
    """
    f, q, llm, rag = (np.asarray(v, dtype=float) for v in (router_scores, question_scores, llm_f1, rag_f1))
    out = {
        "n": len(llm),
        "n_cal": n_cal,
        "n_eval": len(llm) - n_cal,
        "repeats": n_splits,
        "tau_source": tau_source,
        "F1@RR50_Q": matched_budget_f1(q, llm, rag),
        "F1@RR50_F": matched_budget_f1(f, llm, rag),
    }
    columns: dict[str, list[float]] = {k: [] for k in ("f1", "rr", "dF1", "dU", "fix_dF1", "fix_dU")}
    for perm in calibration_splits(len(llm), n_splits, seed):
        cal, ev = perm[:n_cal], perm[n_cal:]
        tau = select_threshold(f[cal], llm[cal], rag[cal], candidates=grid, alpha=alpha)
        base = float(rag[ev].mean())
        for prefix, threshold in (("", tau), ("fix_", tau_source)):
            use = f[ev] > threshold
            f1, rr = float(np.where(use, rag[ev], llm[ev]).mean()), float(use.mean())
            columns[prefix + "dF1"].append(f1 - base)
            columns[prefix + "dU"].append(f1 - alpha * rr - (base - alpha))
            if not prefix:
                columns["f1"].append(f1)
                columns["rr"].append(rr)
    out.update({key + "_mean": float(np.mean(values)) for key, values in columns.items()})
    out["recalibration_change_dF1"] = out["dF1_mean"] - out["fix_dF1_mean"]
    out["recalibration_change_dU"] = out["dU_mean"] - out["fix_dU_mean"]
    return out
