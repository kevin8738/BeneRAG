"""Figure 5 (failure_analysis.pdf, Appendix I.2): missed-benefit rate by sample agreement and confidence bin.

Rows are the no-retrieval sample agreement levels, columns the verbalized-confidence bins; each cell also shows its
share of the test questions. Input: the failure-map statistics of the error analysis
(``experiments/errors/failure_map_stats.py``): ``missed``, ``harmful``, ``grid_missed_rate_pct``, ``grid_share_pct``,
``grid_missed``, ``grid_harmful``, ``conf_bins`` and ``agreement_levels``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benerag.figures.style import use_style

HOT_FRACTION = 0.66
SPARSE_SHARE = 0.05


def share_label(share: float) -> str:
    """Cell share with one decimal, or two decimals for sparse non-empty cells (e.g. 3 of 10,000 = 0.03%)."""
    return f"{share:.2f}%" if 0 < share < SPARSE_SHARE else f"{share:.1f}%"


def failure_map_figure(stats: Mapping, out_dir: str | Path, name: str = "failure_analysis") -> Path:
    """Draw Figure 5 (Appendix I.2) from the failure-map statistics; writes PDF and PNG."""
    if (
        sum(map(sum, stats["grid_missed"])) != stats["missed"]
        or sum(map(sum, stats["grid_harmful"])) != stats["harmful"]
    ):
        raise ValueError("cell counts do not add up to the missed / harmful totals")
    grid = np.asarray(stats["grid_missed_rate_pct"])
    share = np.asarray(stats["grid_share_pct"])
    use_style("default")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    image = ax.imshow(grid, cmap="OrRd", aspect="auto", origin="lower")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            hot = grid[i, j] > np.nanmax(grid) * HOT_FRACTION
            ax.text(
                j,
                i,
                f"{grid[i, j]:.1f}%\n({share_label(share[i, j])})",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if hot else "#222222",
            )
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(stats["conf_bins"], fontsize=9)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels([f"{round(v * 3):d}/3" for v in stats["agreement_levels"]], fontsize=9)
    ax.set_xlabel("Verbalized confidence", fontsize=10)
    ax.set_ylabel("No-retrieval sample agreement", fontsize=10)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Missed-benefit rate (%)", fontsize=9)
    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_dir / f"{name}.pdf"
