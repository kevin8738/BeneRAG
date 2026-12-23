"""Exact-budget comparisons of two routers on the same questions (Table H.1; Appendix H.2, H.6, H.7).

At each budget (30 / 50 / 70% of the questions) each router retrieves for its own top-scored questions (ties broken
by a fresh ``default_rng(42)`` stream per score vector with one draw per budget in the order 30 / 50 / 70%,
``benerag.policy.exact_budget_masks``). The per-question F1 difference of the two served answers is bootstrapped
over questions (B = 10,000, ``default_rng(42)``, ``benerag.stats.paired_bootstrap_ci``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from benerag.policy import BUDGETS, budget_label, exact_budget_masks
from benerag.stats import BootstrapCI


def served_at_budgets(llm_f1: ArrayLike, rag_f1: ArrayLike, scores: ArrayLike) -> dict[float, np.ndarray]:
    """Per-question F1 of the served answer at each exact budget."""
    llm, rag = np.asarray(llm_f1, dtype=float), np.asarray(rag_f1, dtype=float)
    return {b: np.where(mask, rag, llm) for b, mask in exact_budget_masks(scores).items()}


def budget_differences(
    llm_f1: ArrayLike, rag_f1: ArrayLike, scores_a: ArrayLike, scores_b: ArrayLike, budgets: Sequence[float] = BUDGETS
) -> dict[str, np.ndarray]:
    """Per-question F1(a) - F1(b) at each of ``budgets``, keyed ``"30%"`` etc.

    The masks are always drawn at all three budgets, so a budget reported alone keeps the tie-break draw of the full
    comparison.
    """
    served_a, served_b = (served_at_budgets(llm_f1, rag_f1, s) for s in (scores_a, scores_b))
    return {budget_label(b): served_a[b] - served_b[b] for b in budgets}


def ci_counts(cells: Iterable[BootstrapCI]) -> dict[str, int]:
    """Number of difference cells (``mean``, ``ci95``) with a positive point estimate, a 95% CI above zero and a 95%
    CI below zero."""
    cells = list(cells)
    return {
        "point_above_zero": sum(c["mean"] > 0 for c in cells),
        "ci_above_zero": sum(c["ci95"][0] > 0 for c in cells),
        "ci_below_zero": sum(c["ci95"][1] < 0 for c in cells),
        "of": len(cells),
    }
