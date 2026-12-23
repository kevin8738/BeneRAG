"""Markdown rendering of the protocol tables (Tables 3, 6, 19-21, G.1, H.4 and H.5).

Values are printed at four decimals and retrieval rates at three.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from benerag.analysis.reporting import table as table

if TYPE_CHECKING:
    from benerag.protocols.adaptation import AdaptationResult
    from benerag.protocols.evaluation import ConditionRow


def num(value: object, digits: int = 4, signed: bool = False) -> str:
    """Fixed-point number, empty for missing values."""
    if value is None:
        return ""
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def interval(ci: Sequence[float] | None) -> str:
    """``[lo, hi]`` with signs."""
    return "" if not ci else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def frozen_condition_markdown(title: str, rows: Sequence[ConditionRow], routers: Sequence[str]) -> list[str]:
    """Frozen-router table: per condition, RAG F1 / U_call and each router's F1 / RR / U_call / gap to Always RAG."""
    header = ["Condition", "n", "RAG F1", "RAG U_call"] + [
        f"{r} {k}" for r in routers for k in ("F1", "RR", "U_call", "dF1")
    ]
    body = []
    for row in rows:
        cells = [str(row["condition"]), str(row["n"]), num(row["RAG_F1"]), num(row["RAG_U"])]
        for r in routers:
            m = row[r]
            if not isinstance(m, dict):
                raise ValueError(f"{r} must be a router column")
            cells += [num(m["F1"]), num(m["RR"], 3), num(m["U_call"]), num(m["dF1_vs_RAG"], signed=True)]
        body.append(cells)
    return [f"## {title}", ""] + table(header, body)


def adaptation_markdown(title: str, result: AdaptationResult) -> list[str]:
    """Protocol adaptation table plus budgets, comparisons and operating-point intervals."""
    body = []
    for row in result["rows"]:
        gap = row.get("retrained_minus_this")
        diff = f"{num(gap['mean'], signed=True)} {interval(gap['ci95'])}" if gap else ""
        body.append(
            [
                str(row["row"]),
                num(row.get("tau"), 2),
                num(row.get("AUROC")),
                num(row["F1"]),
                num(row["RR"], 3),
                num(row["U_call"]),
                diff,
            ]
        )
    lines = [f"## {title}", "", f"n_val {result['n_val']}, n_test {result['n_test']}", ""]
    lines += table(["Row", "tau", "AUROC", "F1", "RR", "U_call", "retrained - this F1 [95% CI]"], body)
    budgets = ("30%", "50%", "70%")
    sections = (
        (
            "Exact budgets (F1)",
            ["Policy", *budgets],
            [[k] + [num(v[b]) for b in budgets] for k, v in result["budgets"].items()],
        ),
        (
            "Paired differences at the operating points",
            ["Pair", "dF1 [95% CI]", "dU_call [95% CI]"],
            [
                [k] + [f"{num(v[m]['mean'], signed=True)} {interval(v[m]['ci95'])}" for m in ("F1", "U_call")]
                for k, v in result["pairs"].items()
            ],
        ),
        (
            "Exact-budget differences",
            ["Pair", *budgets],
            [
                [k] + [f"{num(v[b]['mean'], signed=True)} {interval(v[b]['ci95'])}" for b in budgets]
                for k, v in result["budget_differences"].items()
            ],
        ),
        (
            "Operating points vs Always RAG",
            ["Policy", "tau", "F1", "RR", "dF1 [95% CI]", "dU_call [95% CI]"],
            [
                [
                    k,
                    num(v["tau"], 2),
                    num(v["F1"]),
                    num(v["RR"], 4),
                    f"{num(v['dF1_vs_RAG']['mean'], signed=True)} {interval(v['dF1_vs_RAG']['ci95'])}",
                    f"{num(v['dU_call_vs_RAG']['mean'], signed=True)} {interval(v['dU_call_vs_RAG']['ci95'])}",
                ]
                for k, v in result["operating_points"].items()
            ],
        ),
    )
    for heading, header, cells in sections:
        if cells:
            lines += ["", f"### {heading}", ""] + table(header, cells)
    return lines
