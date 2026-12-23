"""Result writers of the evaluation scripts (no paper object of their own): JSON next to a Markdown table."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from benerag.io import write_json


def fmt(value: object, signed: bool = False, digits: int = 4) -> str:
    """Number formatting for tables: 4 decimals, CI pairs as [lo, hi], missing values as '-'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"[{value[0]:+.{digits}f}, {value[1]:+.{digits}f}]"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def table(header: Sequence[str], rows: Iterable[Sequence[str]], *, align_numbers: bool = False) -> list[str]:
    """Render preformatted cells, retaining the alignment used in the transfer reports."""
    separator = "|" + "---|" * len(header)
    if align_numbers:
        separator = "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"
    lines = ["| " + " | ".join(header) + " |", separator]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return lines


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[object]], signed: bool = False) -> list[str]:
    """Markdown lines of a table whose cells are formatted with ``fmt``."""
    return table(header, ([fmt(cell, signed) for cell in row] for row in rows))


def metric_table(rows: Mapping[str, Mapping[str, object]], columns: Sequence[str], first: str = "Row") -> list[str]:
    """Markdown table with one line per named row and the given metric columns."""
    return markdown_table([first, *columns], [[name, *(row.get(c) for c in columns)] for name, row in rows.items()])


def write_result(out_dir: str | Path, name: str, payload: Mapping, title: str, lines: Sequence[str]) -> Path:
    """Write ``<name>.json`` and ``<name>.md`` (title plus the given lines); returns the JSON path."""
    return write_report(out_dir, name, payload, [f"# {title}", "", *lines])


def write_report(out_dir: str | Path, name: str, payload: Mapping, lines: Sequence[str]) -> Path:
    """Write a complete Markdown report next to the unrounded JSON result."""
    out_dir = Path(out_dir)
    path = write_json(out_dir / f"{name}.json", payload)
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
