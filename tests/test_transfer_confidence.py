import pytest

from benerag.generation.confidence import FALLBACK, parse_unified


@pytest.mark.parametrize(
    "raw, value, step",
    [
        ("0.85", 0.85, "lead"),
        ("**0.9** because the answer is right", 0.9, "lead"),
        ("1\n\nThe answer is correct.", 1.0, "lead"),
        ("I need to check.\nConfidence: 0.7\nConfidence level: 0.6", 0.6, "confidence_line"),
        ("Looking at this, I'd say **0.95** overall, maybe **0.9**", 0.9, "bold_number"),
        ("Some reasoning.\n0.4\n", 0.4, "bare_line"),
        ("The answer has probability 0.3 of being right, not 2", 0.3, "first_number"),
        ("I cannot judge this answer.", FALLBACK, "none"),
        (None, FALLBACK, "none"),
    ],
)
def test_unified_rule_steps(raw, value, step):
    """Appendix H.1: leading number, last confidence statement, last bold number, last number-only line, first number
    in [0, 1], else 0.5."""
    parsed = parse_unified(raw)
    assert (parsed.value, parsed.step) == (value, step)


def test_out_of_range_lead_falls_through():
    assert parse_unified("85% sure. Confidence: 0.85").step == "confidence_line"
    assert parse_unified("2. **0.5**").value == 0.5


def test_numbered_list_marker_is_not_a_confidence_line():
    parsed = parse_unified("Confidence: 1. The answer is wrong")
    assert (parsed.step, parsed.value) == ("first_number", 1.0)
