"""Figure 3 (main_results_dist5.pdf, Section 4.3): per-dataset F1 and U_call with 95% question-bootstrap CIs.

Bars for the fixed policies, the adaptive references and seed-42 BeneRAG on SQuAD, HotpotQA and AdversarialQA (the
values of Table D.2).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

from benerag.figures.style import F1_DARK, F1_LIGHT, HIGHLIGHT, UTILITY_DARK, UTILITY_LIGHT, use_style

METHODS = ("Always LLM", "Always RAG", "Self-RAG", "SeaKR", "Rowen", "Adaptive-RAG", "SKR", "BeneRAG")
TICK_LABELS = (
    "Always LLM",
    "Always RAG",
    r"Self-RAG$^{\dagger}$",
    r"SeaKR$^{\ddagger}$",
    r"Rowen$^{\ddagger}$",
    r"Adaptive-RAG$^{\ddagger}$",
    r"SKR$^{\ddagger}$",
    r"$\bf{BeneRAG}$",
)
DATASETS = (("squad_v1", "(a) SQuAD"), ("hotpot_qa", "(b) HotpotQA"), ("adversarial_qa", "(c) AdversarialQA"))
BARS = ((-0.19, "f1", F1_LIGHT, F1_DARK), (0.19, "u", UTILITY_LIGHT, UTILITY_DARK))
CROP = Bbox.from_extents(0.0899396745555556, -0.06081175199592784, 10.760122131, 3.807008242111111)
MEDIA_WIDTH = 775.9539794921875


def dataset_panel(ax, rows: Mapping[str, Mapping], title: str) -> None:
    for x, name in enumerate(METHODS):
        stats = rows[name]
        proposed = name == "BeneRAG"
        if proposed:
            ax.axvspan(x - 0.5, x + 0.5, color=HIGHLIGHT, zorder=0)
        for offset, key, light, dark in BARS:
            value, ci = stats[key], stats[key + "_ci"]
            ax.bar(
                x + offset,
                value,
                width=0.38,
                color=dark if proposed else light,
                edgecolor="black" if proposed else "none",
                linewidth=0.8 if proposed else 0,
                zorder=2,
            )
            ax.errorbar(
                x + offset,
                value,
                yerr=[[value - ci[0]], [ci[1] - value]],
                fmt="none",
                ecolor="black",
                elinewidth=1,
                capsize=2.2,
                zorder=3,
            )
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(TICK_LABELS, fontsize=11, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=4)
    ax.set_ylim(0, 0.52)
    ax.set_xlim(-0.65, 7.65)
    ax.set_title(title, fontsize=13, loc="left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_ylabel(r"F1 / $U_{\mathrm{call}}$", fontsize=12.5)
    ax.tick_params(axis="y", labelsize=10.5)


def widen_media_box(path: Path, width: float = MEDIA_WIDTH) -> bool:
    """Pad the PDF media box symmetrically to the given width (cosmetic; needs pypdf)."""
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        return False
    page = PdfReader(str(path)).pages[0]
    extra = (width - float(page.mediabox.width)) / 2
    page.mediabox.lower_left = (float(page.mediabox.left) - extra, float(page.mediabox.bottom))
    page.mediabox.upper_right = (float(page.mediabox.right) + extra, float(page.mediabox.top))
    writer = PdfWriter()
    writer.add_page(page)
    with open(path, "wb") as stream:
        writer.write(stream)
    return True


def main_results_figure(data: Mapping, out_path: str | Path) -> Path:
    """Draw Figure 3 (Section 4.3) from the per-dataset rows of the canonical comparison; returns the PDF path."""
    use_style("embedded")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4))
    for ax, (ds, title) in zip(axes, DATASETS, strict=True):
        dataset_panel(ax, data["per_dataset"][ds], title)
    axes[2].legend(
        [Patch(color=F1_DARK), Patch(color=UTILITY_DARK)],
        ["F1", r"$U_{\mathrm{call}}$"],
        fontsize=9.2,
        loc="upper left",
        framealpha=0.95,
        columnspacing=0.5,
        handlelength=2.5,
    )
    fig.subplots_adjust(left=0.065, right=0.992, bottom=0.295, top=0.885, wspace=0.30)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches=CROP, metadata={"Title": "Per-dataset answer quality and utility"})
    plt.close(fig)
    widen_media_box(out_path)
    return out_path
