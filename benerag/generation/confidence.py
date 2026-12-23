"""Verbalized-confidence parsers: the first-token rule (Appendix A.1) and the unified rule (Appendix H.1).

``first_token`` (branch generators): the first whitespace token as a float if it lies in [0, 1], else 0.5.
``unified`` (every transfer target): the first applicable of, in order,

  lead             a number at the very start of the reply ("0.85", "**0.9**")
  confidence_line  the last explicit statement "Confidence: X" / "Confidence level: X" / "Confidence score: X"
  bold_number      the last bold number "**X**"
  bare_line        the last line that holds only a number
  first_number     the first number in [0, 1] anywhere in the reply

counting only values in [0, 1]; a reply without such a number falls back to 0.5 (step ``none``). The first four steps
only read a confidence the model states explicitly; on one-line replies every step returns the same value as
``first_number``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

FALLBACK = 0.5
NO_NUMBER_STEP = "none"

_NUMBER = r"(\d+(?:\.\d+)?|\.\d+)"
_LEAD = re.compile(r"^\s*\**\s*" + _NUMBER + r"\b")
_CONFIDENCE_LINE = re.compile(
    r"confidence(?:[ \t]+(?:level|score))?[ \t]*\**[ \t]*[:：][ \t]*\**[ \t]*" + _NUMBER + r"(?![.)]\s)", re.I
)
_BOLD = re.compile(r"\*\*\s*" + _NUMBER + r"\s*\*\*")
_BARE_LINE = re.compile(r"^\s*\**\s*" + _NUMBER + r"\s*\**\s*$")
_ANY_NUMBER = re.compile(r"(?<![\d.])" + _NUMBER)


def _in_range(value: str | float) -> bool:
    return 0.0 <= float(value) <= 1.0


def first_token_value(raw: object) -> float | None:
    """The first whitespace token as a float in [0, 1], else None."""
    try:
        value = float(str(raw).strip().split()[0])
    except (ValueError, IndexError):
        return None
    return value if _in_range(value) else None


def parse_first_token(raw: object) -> float:
    """Canonical parser of Appendix A.1: first token in [0, 1], else 0.5."""
    value = first_token_value(raw)
    return FALLBACK if value is None else value


def first_number_value(raw: object) -> float | None:
    """The first number in [0, 1] anywhere in the reply, else None."""
    for match in _ANY_NUMBER.finditer(str(raw)):
        if _in_range(match.group(1)):
            return float(match.group(1))
    return None


def _lead(text: str) -> str | None:
    match = _LEAD.match(text)
    return match.group(1) if match and _in_range(match.group(1)) else None


def _last_of(values: list[str]) -> str | None:
    hits = [v for v in values if _in_range(v)]
    return hits[-1] if hits else None


def _confidence_line(text: str) -> str | None:
    return _last_of(_CONFIDENCE_LINE.findall(text))


def _bold(text: str) -> str | None:
    return _last_of(_BOLD.findall(text))


def _bare_line(text: str) -> str | None:
    return _last_of([m.group(1) for m in (_BARE_LINE.match(line) for line in text.splitlines()) if m])


def _first_number(text: str) -> str | None:
    value = first_number_value(text)
    return None if value is None else repr(value)


UNIFIED_STEPS: tuple[tuple[str, Callable[[str], str | None]], ...] = (
    ("lead", _lead),
    ("confidence_line", _confidence_line),
    ("bold_number", _bold),
    ("bare_line", _bare_line),
    ("first_number", _first_number),
)


class ParsedConfidence(NamedTuple):
    """A parsed verbalized confidence and the rule step that produced it."""

    value: float
    step: str


def parse_unified(raw: object) -> ParsedConfidence:
    """(value, step) under the unified rule of Appendix H.1; step ``none`` means the 0.5 fallback."""
    text = "" if raw is None else str(raw)
    for name, step in UNIFIED_STEPS:
        value = step(text)
        if value is not None:
            return ParsedConfidence(float(value), name)
    return ParsedConfidence(FALLBACK, NO_NUMBER_STEP)
