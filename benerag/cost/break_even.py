"""Retrieval-charge break-even (Appendix G.5, Eq. (G.1)) and the offline supervision cost (Appendix G.5).

With a what-if charge c per retrieval call, a policy with fixed observation cost H, mean RAG generation cost G and
retrieval rate r costs C_B(c) = H + r (G + c) per query, Always RAG costs C_RAG(c) = G + c, and the two are equal at

    c_eq = (C_B(0) - C_RAG(0)) / (1 - r).

BeneRAG's observation is K no-retrieval samples plus one confidence call (prompt plus an 8-token output bound):
H = 0.25 (K llm_in + conf_in) + (s_1 + ... + s_K + 8), and G = 0.25 rag_in + rag_out. Router computation is excluded.
The offline supervision cost charges every training question both branches: n_train x (H + G).
"""

from __future__ import annotations

from dataclasses import dataclass

from benerag.cost.accounting import INPUT_WEIGHT, ComponentMeans, generation_cost

K_OBSERVATION = 3


def observation_tokens(c: ComponentMeans, k: int = K_OBSERVATION) -> tuple[float, float]:
    """Input and output tokens of the BeneRAG observation (K samples and the confidence call)."""
    return k * c.llm_in + c.conf_in, sum(c.sample_out[:k]) + c.conf_out


def observation_cost(c: ComponentMeans, k: int = K_OBSERVATION, input_weight: float = INPUT_WEIGHT) -> float:
    """Fixed observation cost H of Eq. (G.1)."""
    tokens_in, tokens_out = observation_tokens(c, k)
    return generation_cost(tokens_in, tokens_out, input_weight)


def rag_generation_cost(c: ComponentMeans, input_weight: float = INPUT_WEIGHT) -> float:
    """Mean RAG generation cost G of Eq. (G.1)."""
    return generation_cost(c.rag_in, c.rag_out, input_weight)


def policy_tokens(c: ComponentMeans, rr: float, k: int = K_OBSERVATION) -> tuple[float, float]:
    """Mean input and output tokens of a BeneRAG policy with retrieval rate ``rr``."""
    tokens_in, tokens_out = observation_tokens(c, k)
    return tokens_in + rr * c.rag_in, tokens_out + rr * c.rag_out


@dataclass(frozen=True)
class BreakEven:
    """Costs at zero retrieval charge and the break-even charge c_eq of one policy (Eq. (G.1))."""

    cost_policy: float
    cost_rag: float
    rr: float

    @property
    def fixed_overhead(self) -> float:
        """H recovered from the policy cost: C_B(0) - r G."""
        return self.cost_policy - self.rr * self.cost_rag

    @property
    def charge(self) -> float | None:
        """c_eq = (C_B(0) - C_RAG(0)) / (1 - r) of Eq. (G.1); undefined for a policy that always retrieves."""
        return (self.cost_policy - self.cost_rag) / (1 - self.rr) if self.rr < 1 else None


def offline_supervision_cost(n_train: int, c: ComponentMeans, k: int = K_OBSERVATION,
                             input_weight: float = INPUT_WEIGHT) -> float:
    """Offline supervision cost of Appendix G.5: branch generation for ``n_train`` questions, n_train x (H + G)."""
    return n_train * (observation_cost(c, k, input_weight) + rag_generation_cost(c, input_weight))
