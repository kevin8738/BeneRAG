"""Figure 4 (Appendix G.5): draw the measured latency and execution-run quality of the execution benchmark.

Reads:  the per-method table of experiments/cost/analyze_execution_benchmark.py (--table, columns method, n, errors,
        mean_latency_s, F1; default outputs/cost/execution_benchmark/analysis/figure_data.csv).
Writes: <out-dir>/quality_execution_cost.{pdf,png}.

Example:
    python experiments/figures/execution_cost.py
"""

from __future__ import annotations

import argparse

import pandas as pd

from benerag.figures.execution_cost import execution_cost_figure
from benerag.paths import cost_dir, figures_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=str(cost_dir("execution_benchmark", "analysis", "figure_data.csv")))
    ap.add_argument("--out-dir", default=str(figures_dir()))
    args = ap.parse_args()
    execution_cost_figure(pd.read_csv(args.table).set_index("method"), args.out_dir)


if __name__ == "__main__":
    main()
