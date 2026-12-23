"""Decision-threshold sweep of a fixed estimator (Figure 2(c), Appendix G.3).

The threshold runs over 0, 0.01, ..., 1 (retrieve iff score > t, Eq. (6)). For each utility weight alpha the best
sweep threshold and its U_call = F1 - alpha RR (Eq. (7)) are compared with U_call at the validation-selected tau*.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from benerag.metrics import u_call

SWEEP_GRID = np.round(np.arange(0.0, 1.001, 0.01), 3)
ALPHAS = (0.05, 0.1, 0.2)

# The serialized report has scalar metrics, one row per requested alpha and the full sweep curve.
SweepReport = dict[str, float | dict[str, float] | dict[str, list[float]]]


def threshold_sweep(
    test_scores: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray, tau_star: float, alphas: Sequence[float] = ALPHAS
) -> SweepReport:
    """F1 / RR curve over the sweep grid, the selected operating point, the sweep peak and the alpha table."""
    rr = np.array([(test_scores > t).mean() for t in SWEEP_GRID])
    f1 = np.array([np.where(test_scores > t, rag_f1, llm_f1).mean() for t in SWEEP_GRID])
    use = test_scores > tau_star
    peak = int(np.argmax(f1))
    star = int(np.round(tau_star * 100))
    out: SweepReport = {
        "always_llm_F1": float(llm_f1.mean()),
        "always_rag_F1": float(rag_f1.mean()),
        "tau_star": float(round(tau_star, 4)),
        "RR_at_tau_star": float(use.mean()),
        "F1_at_tau_star": float(np.where(use, rag_f1, llm_f1).mean()),
        "peak_F1": float(f1[peak]),
        "peak_RR": float(rr[peak]),
        "peak_tau": float(SWEEP_GRID[peak]),
    }
    for alpha in alphas:
        utility = u_call(f1, rr, alpha)
        best = int(np.argmax(utility))
        out[f"alpha_{alpha:g}"] = {
            "best_tau": float(SWEEP_GRID[best]),
            "best_U_call": float(utility[best]),
            "U_call_at_tau_star": float(utility[star]),
        }
    out["curve"] = {"tau": SWEEP_GRID.tolist(), "rr": rr.tolist(), "f1": f1.tolist()}
    return out
