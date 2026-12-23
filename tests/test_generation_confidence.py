import pytest

from benerag.generation.confidence import first_token_value, parse_first_token, parse_unified


@pytest.mark.parametrize("raw, value", [("0.85", 0.85), (" 0.3 likely", 0.3), ("1.2", 0.5), ("", 0.5),
                                        ("High", 0.5), ("nan", 0.5), ("0.9.", 0.5)])
def test_first_token_rule(raw, value):
    assert parse_first_token(raw) == value


def test_first_token_value_marks_fallbacks():
    assert first_token_value("0.5") == 0.5
    assert first_token_value("about 0.5") is None


@pytest.mark.parametrize("raw, value, step", [("I'd say 0.7", 0.7, "first_number"),
                                              ("score 5 then .4", 0.4, "first_number"),
                                              ("x1.0", 1.0, "first_number"), ("none", 0.5, "none"),
                                              ("100% sure, 0.95", 0.95, "first_number")])
def test_first_number_step(raw, value, step):
    assert parse_unified(raw) == (value, step)


@pytest.mark.parametrize("raw, value, step", [
    ("0.85", 0.85, "lead"),
    ("**0.9** because", 0.9, "lead"),
    ("I think step 2 matters.\nConfidence: 0.8", 0.8, "confidence_line"),
    ("Confidence level: **0.6**\nfinal confidence score: 0.7", 0.7, "confidence_line"),
    ("Some text with **0.4** and **0.3**", 0.3, "bold_number"),
    ("Reasoning 2 steps\n0.65", 0.65, "bare_line"),
    ("Out of 10 I'd say 0.75 overall", 0.75, "first_number"),
    ("I cannot judge this.", 0.5, "none"),
])
def test_unified_rule_steps(raw, value, step):
    assert parse_unified(raw) == (value, step)
