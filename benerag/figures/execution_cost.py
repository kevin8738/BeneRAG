"""Figure 4 (quality_execution_cost.pdf, Appendix G.5): measured execution cost and quality of Table 16.

Panels: (a) mean wall-clock latency per method on the 500-question shared-corpus execution benchmark (log scale),
(b) execution-run F1 against mean latency for Always RAG, Q-B and the parallel and sequential BeneRAG schedules.
Input: the per-method table of ``experiments/cost/analyze_execution_benchmark.py`` with columns method, n, errors,
mean_latency_s, F1 (composed control rows in that table are not plotted).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from benerag.figures.style import COST_BLUE, COST_GRAY, COST_ORANGE, TEXT, clean_axes, use_style

METHODS = (
    "always_llm",
    "always_rag",
    "selfrag",
    "seakr",
    "rowen",
    "adaptive_rag",
    "skr",
    "benerag_par",
    "qb",
    "benerag_seq",
)
LABELS = (
    "Always LLM",
    "Always RAG",
    r"Self-RAG$^\dagger$",
    r"SeaKR$^\ddagger$",
    r"Rowen$^\ddagger$",
    r"Adaptive-RAG$^\ddagger$",
    r"SKR$^\ddagger$",
    r"BeneRAG $K=3$ parallel",
    "Q-B",
    r"BeneRAG $K=3$ sequential",
)
FIXED = ("always_llm", "always_rag")
POINTS = (
    ("always_rag", "o", COST_GRAY, "Always RAG", (8, 5), "left"),
    ("qb", "D", COST_BLUE, "Q-B", (8, 7), "left"),
    ("benerag_par", "s", COST_ORANGE, r"$K=3$ parallel", (0, 9), "center"),
    ("benerag_seq", "^", COST_ORANGE, r"$K=3$ sequential", (-7, -15), "right"),
)


def bar_color(method: str) -> str:
    return COST_GRAY if method in FIXED else COST_ORANGE if method.startswith("benerag") else COST_BLUE


def latency_panel(ax, table: pd.DataFrame) -> None:
    for y, method in enumerate(METHODS):
        value = table.loc[method, "mean_latency_s"]
        ax.barh(y, value, height=0.64, color=bar_color(method), zorder=3)
        ax.text(value * 1.06, y, f"{value:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(METHODS)), LABELS, fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.2, 40)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.set_xlabel("Mean latency (s/query; log scale)", fontsize=11)
    ax.set_title("(a) Measured mean latency", loc="left", fontsize=12)
    ax.grid(axis="x", alpha=0.22)


def quality_panel(ax, table: pd.DataFrame) -> None:
    for method, marker, color, label, offset, ha in POINTS:
        row = table.loc[method]
        ax.scatter(row.mean_latency_s, row.F1, s=85, marker=marker, color=color, zorder=4)
        ax.annotate(
            label,
            (row.mean_latency_s, row.F1),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=10,
            color=TEXT,
        )
    ax.set_xlim(0.2, 1.2)
    ax.set_ylim(0.495, 0.563)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1, 1.2])
    ax.set_xlabel("Mean latency (s/query)", fontsize=11)
    ax.set_ylabel("Execution-run F1", fontsize=11)
    ax.set_title("(b) Execution-run quality and latency", loc="left", fontsize=12)
    ax.grid(axis="y", alpha=0.22)


def execution_cost_figure(table: pd.DataFrame, out_dir: str | Path, name: str = "quality_execution_cost") -> Path:
    """Draw Figure 4 (Appendix G.5) from the per-method execution table (indexed by method); writes PDF and PNG."""
    failed = [m for m in METHODS if "errors" in table and table.loc[m, "errors"] != 0]
    if failed:
        raise ValueError(f"execution errors for {failed}")
    use_style("default")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.12, 1]})
    latency_panel(left, table)
    quality_panel(right, table)
    for ax in (left, right):
        clean_axes(ax)
    fig.tight_layout(w_pad=2)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_dir / f"{name}.pdf"
