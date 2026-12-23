"""Figure 5 (Appendix I.2): draw the missed-benefit failure map from the error-analysis statistics.

Reads:  the failure-map statistics of experiments/errors/failure_map_stats.py (--stats, failure_map_stats.json).
Writes: <out-dir>/failure_analysis.{pdf,png}.

Example:
    python experiments/figures/failure_map.py --stats outputs/errors/failure_map_stats.json
"""

from __future__ import annotations

import argparse

from benerag.figures.failure_map import failure_map_figure
from benerag.io import read_json
from benerag.paths import errors_dir, figures_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", default=str(errors_dir("failure_map_stats.json")))
    ap.add_argument("--out-dir", default=str(figures_dir()))
    args = ap.parse_args()
    failure_map_figure(read_json(args.stats), args.out_dir)


if __name__ == "__main__":
    main()
