"""Figure 2 (Section 4.2): draw the AUROC, exact-budget and threshold-sweep panels of the supervision comparison.

Reads:  <outputs>/evaluation/supervision_diagnostics.json (--diagnostics, panel a), exact_budget_tables.json
        (--budgets, panel b) and threshold_sweep.json (--sweep, panel c).
Writes: <outputs>/figures/matched_budget_f1.pdf (--out).

Example:
    python experiments/figures/matched_budget.py
"""

from __future__ import annotations

import argparse

from benerag.figures.matched_budget import matched_budget_figure
from benerag.io import read_json
from benerag.paths import evaluation_dir, figures_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diagnostics", default=str(evaluation_dir("supervision_diagnostics.json")))
    ap.add_argument("--budgets", default=str(evaluation_dir("exact_budget_tables.json")))
    ap.add_argument("--sweep", default=str(evaluation_dir("threshold_sweep.json")))
    ap.add_argument("--out", default=str(figures_dir() / "matched_budget_f1.pdf"))
    args = ap.parse_args()
    matched_budget_figure(read_json(args.diagnostics)["rows"], read_json(args.budgets)["budget_F1"],
                          read_json(args.sweep), args.out)


if __name__ == "__main__":
    main()
