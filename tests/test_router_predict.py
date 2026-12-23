"""Observation helpers of ``benerag.router.predict`` (Eq. (4), Appendices A.1, C.1 and H.1); no model is loaded."""

from benerag.router.predict import Observation, observation_messages
from benerag.router.serialize import serialize_observation


def test_observation_text_keeps_the_first_three_samples():
    obs = Observation("Who wrote Hamlet?", ["Shakespeare", "William Shakespeare", "Marlowe", "Kyd"], 0.9)
    assert obs.text() == serialize_observation("Who wrote Hamlet?", ["Shakespeare", "William Shakespeare", "Marlowe"],
                                               0.9)


def test_confidence_reply_uses_the_unified_rule():
    assert Observation.from_reply("q", ["a"], "Confidence: 0.75").confidence == 0.75
    assert Observation.from_reply("q", ["a"], "no number").confidence == 0.5


def test_observation_messages():
    messages = observation_messages("Who wrote Hamlet?", "Shakespeare")
    assert set(messages) == {"llm", "conf"}
    assert messages["llm"][-1]["content"] == "Question: Who wrote Hamlet?\nAnswer:"
    assert "Answer: Shakespeare" in messages["conf"][-1]["content"]
    assert set(observation_messages("q")) == {"llm"}
