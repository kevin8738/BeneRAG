import numpy as np
import pytest

from benerag.policy import (
    BUDGETS,
    UCALL_GRID,
    exact_budget_f1,
    exact_budget_masks,
    invoke,
    rate_matched_threshold,
    select_threshold,
    threshold_candidates,
)


def test_paper_grid():
    assert len(UCALL_GRID) == 93
    assert UCALL_GRID[0] == pytest.approx(0.02) and UCALL_GRID[-1] == pytest.approx(0.94)
    assert UCALL_GRID[55] == pytest.approx(0.57)


def test_invoke_is_strict():
    assert invoke([0.5, 0.57, 0.6], 0.57).tolist() == [False, False, True]


def test_select_threshold_first_maximizer():
    scores = np.array([0.105, 0.255, 0.605, 0.905])
    llm = np.array([1.0, 1.0, 0.0, 0.0])
    rag = np.array([0.0, 0.0, 1.0, 1.0])
    tau = select_threshold(scores, llm, rag)
    # every grid tau in [0.26, 0.60] gives the oracle policy; the first maximizer is the smallest of them
    assert tau == pytest.approx(0.26)
    assert select_threshold(scores, llm, rag, alpha=0.0) == pytest.approx(0.26)


def test_candidate_rules():
    s = np.array([0.0, 1.0, 1.0, 3.0])
    assert len(threshold_candidates(s, "linspace200")) == 198
    np.testing.assert_allclose(threshold_candidates(s, "midpoints"), [0.5, 2.0])


def test_rate_matched_threshold():
    s = np.linspace(0, 1, 101)
    tau = rate_matched_threshold(s, 0.5)
    assert abs((s > tau).mean() - 0.5) < 0.011


def test_exact_budget_masks_sizes_and_draw_order():
    rng = np.random.default_rng(1)
    s = np.round(rng.random(1000), 1)
    masks = exact_budget_masks(s)
    assert [int(m.sum()) for m in masks.values()] == [300, 500, 700]
    ref = np.random.default_rng(42)
    for b in BUDGETS:
        order = np.lexsort((ref.random(1000), -s))
        expected = np.zeros(1000, bool)
        expected[order[: int(round(b * 1000))]] = True
        assert np.array_equal(expected, masks[b])


def test_budget_f1():
    s = np.array([0.9, 0.1, 0.5, 0.7])
    llm = np.array([0.0, 1.0, 0.5, 0.0])
    rag = np.array([1.0, 0.0, 0.5, 1.0])
    f1 = exact_budget_f1(s, llm, rag, budgets=(0.5,))
    assert f1[0.5] == pytest.approx(1.0 / 4 * (1 + 1 + 0.5 + 1))


def test_standard_budgets_keep_their_draw_when_filtered_or_reordered():
    scores = np.full(50, 0.4)
    reference = exact_budget_masks(scores)
    for budgets in [(0.5,), (0.7, 0.3), (0.5, 0.3, 0.7)]:
        masks = exact_budget_masks(scores, budgets)
        assert list(masks) == list(budgets)
        for budget, mask in masks.items():
            np.testing.assert_array_equal(mask, reference[budget])
