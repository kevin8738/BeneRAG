"""Shared style of Figures 2-5: palettes, rc settings and axis formatting."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

# Figure 2 (supervision target and retrieval allocation)
BLUE, LIGHT_BLUE, ORANGE, GRAY = "#0072B2", "#56B4E9", "#B55C00", "#606060"
# Figure 3 (per-dataset quality and utility): light bars for references, dark bars for BeneRAG
F1_LIGHT, F1_DARK, UTILITY_LIGHT, UTILITY_DARK = "#a8c4e0", "#1f6fb2", "#f5c99b", "#ee7d1c"
HIGHLIGHT = "#fff3e4"
# Figures 4 and 5
COST_GRAY, COST_BLUE, COST_ORANGE = "#8a8a8a", "#1f77b4", "#ff7f0e"
TEXT = "#333333"

EMBEDDED_FONTS: dict[RcKeyType, object] = {"pdf.fonttype": 42, "ps.fonttype": 42}
SERIF_PAPER: dict[RcKeyType, object] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 10.5,
    "legend.fontsize": 9.5,
    **EMBEDDED_FONTS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.facecolor": "white",
}


STYLES: dict[str, dict[RcKeyType, object]] = {"serif": SERIF_PAPER, "embedded": EMBEDDED_FONTS, "default": {}}


def use_style(name: str) -> None:
    """Reset matplotlib to its defaults and apply a named style: 'serif' (Figure 2), 'embedded' (Figure 3, TrueType
    fonts in the PDF) or 'default' (Figures 4 and 5)."""
    plt.rcdefaults()
    plt.rcParams.update(STYLES[name])


def format_grid_axis(ax) -> None:
    """Light horizontal grid, short ticks and two-decimal y labels (Figure 2 panels)."""
    ax.grid(axis="y", color="#dedede", lw=0.55, zorder=0)
    ax.tick_params(width=0.7, length=3)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def clean_axes(ax) -> None:
    """Remove the top / right spines and darken the remaining ones (Figure 4 panels)."""
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(TEXT)
    ax.tick_params(labelsize=10, colors=TEXT)
