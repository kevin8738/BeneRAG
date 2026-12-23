"""Applying a trained router to new questions (Section 3): observation O(q) (Eq. (4)), score (Eq. (5)), decision (Eq. (6)).

For one question, a black-box generator provides the observation the router reads: ``K = 3`` sampled no-retrieval
answers (the ``llm`` prompt and sampling settings of Appendix A.1) and a verbalized confidence about the first sample
(the ``conf`` prompt). ``observation_messages`` returns those prompts; a raw confidence reply is parsed with the
unified rule of Appendix H.1, which the paper applies to every generator other than the source. The router retrieves
when its score exceeds tau; ``SOURCE_TAU`` is the validation-selected threshold of the seed-42 BeneRAG router
(Section 4.1), kept fixed in the transfer experiments of Section 4.4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from benerag.generation.confidence import parse_unified
from benerag.generation.prompts import Messages, job_messages
from benerag.policy import invoke
from benerag.router.frame import K_SAMPLES
from benerag.router.score import CheckpointScorer
from benerag.router.serialize import serialize_observation

SOURCE_TAU = 0.57


@dataclass(frozen=True)
class Observation:
    """O(q) of Eq. (4): the question, the sampled no-retrieval answers and the verbalized confidence in [0, 1]."""

    question: str
    samples: Sequence[str]
    confidence: float | None

    @classmethod
    def from_reply(cls, question: str, samples: Sequence[str], confidence_reply: str) -> Observation:
        """Observation with the confidence parsed from the generator's raw reply (Appendix H.1)."""
        return cls(question, samples, parse_unified(confidence_reply).value)

    def text(self) -> str:
        """Router input text (Appendix C.1) built from the first K = 3 samples."""
        return serialize_observation(self.question, list(self.samples)[:K_SAMPLES], self.confidence)


def observation_messages(question: str, first_sample: str | None = None) -> dict[str, Messages]:
    """Chat messages that elicit the observation: ``llm`` (send K = 3 times with sampling) and, once the first sample
    is known, ``conf``."""
    messages = {"llm": job_messages("llm", question)}
    if first_sample is not None:
        messages["conf"] = job_messages("conf", question, first_sample)
    return messages


class RouterPredictor(CheckpointScorer):
    """A released router checkpoint: routing scores b_theta(q) and retrieval decisions for observations."""

    def scores(self, observations: Sequence[Observation]) -> np.ndarray:
        """Routing scores b_theta(q) in [0, 1] (Eq. (5)), one per observation."""
        return self.score_texts([o.text() for o in observations])

    def decide(self, observations: Sequence[Observation], tau: float = SOURCE_TAU) -> np.ndarray:
        """Retrieval decisions r(q) = 1[b_theta(q) > tau] (Eq. (6))."""
        return invoke(self.scores(observations), tau)
