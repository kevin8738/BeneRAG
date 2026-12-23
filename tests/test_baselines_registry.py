import numpy as np
import pytest

from benerag.baselines import adaptive_rag, info_need, skr
from benerag.baselines.registry import BASELINES, decision_rule


def test_registered_methods():
    assert set(BASELINES) == {
        "self_rag",
        "seakr",
        "rowen",
        "adaptive_rag",
        "skr",
        "info_need_probability",
        "info_need_yes_no",
    }
    with pytest.raises(KeyError):
        decision_rule("flare")


def test_fixed_thresholds():
    assert decision_rule("seakr").select() == -6.0
    assert decision_rule("rowen").select() == 0.6
    assert decision_rule("self_rag").select() == 0.2
    assert decision_rule("seakr").decide([-6.0, -5.9, -7.0], -6.0).tolist() == [False, True, False]
    assert decision_rule("rowen").decide([0.5, 0.6, 2 / 3], 0.6).tolist() == [True, False, False]


def test_validation_selected_threshold_is_first_maximizer():
    scores = np.array([0.105, 0.255, 0.605, 0.905])
    llm = np.array([1.0, 1.0, 0.0, 0.0])
    rag = np.array([0.0, 0.0, 1.0, 1.0])
    assert decision_rule("adaptive_rag").select(scores, llm, rag) == pytest.approx(0.26)
    assert decision_rule("info_need_probability").select(scores, llm, rag) == 0.26


def test_candidate_grids():
    assert len(adaptive_rag.TAU_GRID) == 96
    assert adaptive_rag.TAU_GRID[-1] == pytest.approx(0.97)
    assert info_need.TAU_GRID[5] == 0.07 and len(info_need.TAU_GRID) == 93
    grid = skr.tau_candidates(np.array([0.1, 0.5, 0.9]))
    assert len(grid) == 198 and 0.1 < grid[0] < grid[-1] < 0.9


def test_yes_no_rule_retrieves_on_yes():
    assert decision_rule("info_need_yes_no").decide([1.0, 0.0], 0.5).tolist() == [True, False]
