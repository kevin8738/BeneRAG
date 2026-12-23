"""Figure 2 (matched_budget_f1.pdf, Section 4.2): supervision target and retrieval allocation.

Panels: (a) correctness / benefit AUROC of F-C, F-B and BeneRAG (Table 7), (b) F1 at exact 30/50/70% budgets
(Table 8), (c) BeneRAG F1 vs retrieval rate over the threshold sweep with the selected tau* (Appendix G.3).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from benerag.figures.style import BLUE, GRAY, LIGHT_BLUE, ORANGE, format_grid_axis, use_style

AUROC_BARS = (("F-C", ORANGE), ("F-B", LIGHT_BLUE), ("BeneRAG", BLUE))
BUDGET_LINES = (
    ("Q-C", ORANGE, "--", "s"),
    ("F-C", ORANGE, "-", "s"),
    ("Q-B", LIGHT_BLUE, "--", "o"),
    ("F-B", LIGHT_BLUE, "-", "o"),
    ("BeneRAG", BLUE, "-", "D"),
)
BUDGETS = (30, 50, 70)
LEGEND_ORDER = (0, 2, 1, 3, 4)
SMALL_LEGEND = {
    "frameon": True,
    "facecolor": "white",
    "edgecolor": "#d0d0d0",
    "framealpha": 1,
    "handlelength": 1.3,
    "handletextpad": 0.4,
    "labelspacing": 0,
    "borderpad": 0.20,
    "borderaxespad": 0.4,
}
F1_LIMITS = (0.220, 0.470)
F1_TICKS = [0.24, 0.28, 0.32, 0.36, 0.40, 0.44]


def auroc_panel(ax, diagnostics: Mapping[str, Mapping[str, float]]) -> None:
    for i, (name, color) in enumerate(AUROC_BARS):
        values = [diagnostics[name][k] for k in ("correctness_AUROC", "benefit_AUROC")]
        positions = [j + (i - 1) * 0.24 for j in (0, 1)]
        ax.bar(positions, values, width=0.22, label=name, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for j, (position, value) in enumerate(zip(positions, values, strict=True)):
            offset = 3 if i == 0 else ([[0, 8], [8, 0]][i - 1][j])
            ax.annotate(
                f"{value:.4f}",
                (position, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=color,
                zorder=5,
            )
    ax.set(
        xlabel="Evaluation target",
        ylabel="AUROC",
        xlim=(-0.7, 1.7),
        ylim=(0, 1),
        xticks=[0, 1],
        yticks=[0, 0.5, 1],
        title="(a) AUROC",
    )
    ax.set_xticklabels(["Cor.", "Ben."])
    format_grid_axis(ax)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=6.3,
        handlelength=0.9,
        handletextpad=0.3,
        columnspacing=0.5,
        borderaxespad=0,
    )


def budget_panel(ax, budget_f1: Mapping[str, Mapping[str, float]]) -> None:
    for name, color, style, marker in BUDGET_LINES:
        ys = [budget_f1[name][f"F1@{b}%"] for b in BUDGETS]
        ax.plot(
            list(BUDGETS),
            ys,
            label=name,
            color=color,
            linestyle=style,
            marker=marker,
            lw=1.15,
            markersize=3.1,
            markerfacecolor="white" if name.startswith("Q") else color,
            markeredgewidth=0.8,
            zorder=3,
        )
    ax.set(
        xlabel="Retrieval budget (%)",
        ylabel="Answer F1",
        xlim=(27, 73),
        ylim=F1_LIMITS,
        xticks=list(BUDGETS),
        yticks=F1_TICKS,
        title="(b) Equal-budget F1",
    )
    format_grid_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        [handles[i] for i in LEGEND_ORDER],
        [labels[i] for i in LEGEND_ORDER],
        loc="lower right",
        ncol=1,
        fontsize=6.7,
        **SMALL_LEGEND,
    )


def sweep_panel(ax, sweep: Mapping) -> None:
    llm, rag = sweep["always_llm_F1"], sweep["always_rag_F1"]
    rr, f1 = sweep["RR_at_tau_star"], sweep["F1_at_tau_star"]
    ax.plot(sweep["curve"]["rr"], sweep["curve"]["f1"], color=BLUE, lw=1.4, label="BeneRAG", zorder=3)
    ax.plot([0, 1], [llm, rag], color="#929292", lw=1, linestyle="--", label="Random", zorder=2)
    ax.scatter([rr], [f1], s=23, facecolor=BLUE, edgecolor="white", linewidth=0.7, label=r"Selected $\tau^*$", zorder=5)
    ax.scatter([0, 1], [llm, rag], s=13, color=GRAY, marker="s", zorder=4)
    ax.annotate("Always LLM", (0, llm), xytext=(4, 6), textcoords="offset points", fontsize=6.8, color=GRAY, ha="left")
    ax.annotate(
        "Always RAG",
        (1, rag),
        xytext=(-3, -11),
        textcoords="offset points",
        fontsize=6.8,
        color=GRAY,
        ha="right",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
    )
    ax.set(
        xlabel="Retrieval rate (RR)",
        ylabel="Answer F1",
        xlim=(-0.035, 1.045),
        ylim=F1_LIMITS,
        xticks=[0, 0.5, 1],
        yticks=F1_TICKS,
        title="(c) Threshold sweep",
    )
    format_grid_axis(ax)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(loc="lower right", ncol=1, fontsize=7, **SMALL_LEGEND)


def matched_budget_figure(diagnostics: Mapping, budget_f1: Mapping, sweep: Mapping, out_path: str | Path) -> Path:
    """Draw Figure 2 (Section 4.2) from the diagnostics rows, the exact-budget rows and the threshold sweep; returns
    the PDF path."""
    use_style("serif")
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.85), gridspec_kw={"width_ratios": [1, 1.10, 1.17]})
    auroc_panel(axs[0], diagnostics)
    budget_panel(axs[1], budget_f1)
    sweep_panel(axs[2], sweep)
    for ax in axs:
        ax.xaxis.label.set_size(7.6)
        ax.yaxis.label.set_size(8)
        ax.set_title(ax.get_title(), fontsize=8, pad=17)
        ax.tick_params(labelsize=7.2)
    fig.subplots_adjust(left=0.092, right=0.987, bottom=0.24, top=0.79, wspace=0.43)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, metadata={"Title": "Supervision target and retrieval allocation"})
    plt.close(fig)
    return out_path
