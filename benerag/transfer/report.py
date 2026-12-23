"""Number formatting and Markdown tables of the transfer reports (Table 4; Tables 17-18; Appendix H).

Values are written unrounded to JSON; the Markdown reports round them as the tables print them (RR to three
decimals with decimal half-up rounding, other values to four).
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal


def num(value: float, digits: int = 4) -> str:
    """Fixed-point value."""
    return f"{value:.{digits}f}"


def signed(value: float, digits: int = 4) -> str:
    """Fixed-point value with an explicit sign."""
    return f"{value:+.{digits}f}"


def with_ci(value: float, ci95: Sequence[float], digits: int = 4) -> str:
    """``+0.0123 [+0.0050, +0.0190]``."""
    return f"{signed(value, digits)} [{signed(ci95[0], digits)}, {signed(ci95[1], digits)}]"


def half_up(value: float, digits: int = 3) -> str:
    """Decimal half-up rounding of the shortest repr (an exact tie such as 0.5485 prints as 0.549)."""
    quantum = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Markdown table lines (first column left-aligned, the others right-aligned)."""
    align = ["---"] + ["---:"] * (len(header) - 1)
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |",
            *["| " + " | ".join(str(c) for c in row) + " |" for row in rows]]
