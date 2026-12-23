"""Figure 3 (Section 4.3): draw the per-dataset F1 and U_call bars of the canonical comparison.

Reads:  <outputs>/evaluation/main_results_data.json (--data, written by experiments/evaluation/canonical_comparison.py).
Writes: <outputs>/figures/main_results_dist5.pdf (--out).

Example:
    python experiments/figures/main_results.py
"""

from __future__ import annotations

import argparse

from benerag.figures.main_results import main_results_figure
from benerag.io import read_json
from benerag.paths import evaluation_dir, figures_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(evaluation_dir("main_results_data.json")))
    ap.add_argument("--out", default=str(figures_dir() / "main_results_dist5.pdf"))
    args = ap.parse_args()
    main_results_figure(read_json(args.data), args.out)


if __name__ == "__main__":
    main()
