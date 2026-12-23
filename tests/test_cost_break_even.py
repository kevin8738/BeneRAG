import pytest

from benerag.cost import accounting, break_even
from benerag.cost.accounting import ComponentMeans

C = ComponentMeans(llm_in=48.0, sample_out=(4.0, 5.0, 6.0), conf_in=60.0, conf_out=8.0, rag_in=544.0, rag_out=4.0)


def test_observation_and_rag_costs():
    assert break_even.observation_tokens(C) == (3 * 48 + 60, 4 + 5 + 6 + 8)
    assert break_even.observation_cost(C) == pytest.approx(0.25 * 204 + 23)
    assert break_even.rag_generation_cost(C) == pytest.approx(0.25 * 544 + 4)


def test_break_even_charge_equalizes_costs():
    h, g = break_even.observation_cost(C), break_even.rag_generation_cost(C)
    tokens_in, tokens_out = break_even.policy_tokens(C, 0.8, break_even.K_OBSERVATION)
    result = break_even.BreakEven(accounting.generation_cost(tokens_in, tokens_out), g, 0.8)
    assert result.fixed_overhead == pytest.approx(h)
    assert result.cost_policy == pytest.approx(h + 0.8 * g)
    assert result.charge == pytest.approx((h + 0.8 * g - g) / 0.2)
    c = result.charge
    assert c is not None
    assert result.cost_policy + result.rr * c == pytest.approx(result.cost_rag + c)
    assert break_even.BreakEven(200.0, 140.0, 1.0).charge is None


def test_offline_supervision_cost():
    total = break_even.offline_supervision_cost(10, C)
    assert total == pytest.approx(10 * (break_even.observation_cost(C) + break_even.rag_generation_cost(C)))
