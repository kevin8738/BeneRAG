"""Tables 8-9, Figure 2(b), five-seed budget results (Section 4.2; Appendices D.1, G.4): F1 at exact retrieval budgets.

Each router retrieves for its own top 30/50/70% of the canonical test questions (Appendix D.1). Seed-42 rows, the
confidence trigger and the outcome oracle give Table 8; paired differences with question-bootstrap CIs give Table 9
(and BeneRAG minus the separately trained within-environment F-B control, text after Table 9) and the F-B - Q-B
differences of Section 4.2; seeds 42-46 give the five-seed mean differences BeneRAG - F-C and F-B - F-C (Appendix
G.4, Abstract) and the Q-B - F-C summary with per-seed and pooled CIs (Section 4.2, Appendix D.1).

Reads:  the router frame (outcomes, confidence trigger) and the score files of qc (seed 42), qb, fc, fb and benerag
        (seeds 42-46) and fb_same-device_s42 (--scores-dir / --score-map).
Writes: <out-dir>/exact_budget_tables.{json,md}.

Example:
    python experiments/evaluation/exact_budget_tables.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.budgets import BUDGET_KEYS, exact_budget_tables
from benerag.analysis.reporting import markdown_table, metric_table, write_result
from benerag.analysis.sources import TRIGGER_COLUMNS, add_input_arguments, registry_from_args
from benerag.paths import evaluation_dir
from benerag.router.frame import EVAL_COLUMNS, load_split


def report_lines(tables: dict) -> list[str]:
    lines = ["## F1 at exact budgets (seed 42)", ""]
    lines += metric_table(tables["budget_F1"], list(BUDGET_KEYS))
    lines += ["", "## Paired differences (seed 42, 95% CI)", ""]
    lines += markdown_table(["Difference", *BUDGET_KEYS],
                            [[name, *(f"{d[k]['mean']:+.4f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]"
                                      for k in BUDGET_KEYS)] for name, d in tables["paired_differences"].items()])
    lines += ["", "## Five-seed mean differences", ""]
    lines += markdown_table(["Difference", *BUDGET_KEYS],
                            [[name, *(f"{d[k]:+.4f}" for k in BUDGET_KEYS)]
                             for name, d in tables["five_seed_differences"].items()])
    for name, summary in tables["five_seed_summaries"].items():
        lines += ["", f"## Five-seed {name} with pooled CI", ""]
        lines += markdown_table(["Budget", "mean", "positive seeds", "p", "pooled 95% CI"],
                                [[k, f"{s['mean']:+.4f}", s["n_positive"], f"{s['p_two_sided']:.3g}", s["pooled_ci95"]]
                                 for k, s in summary.items()])
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    test = load_split(args.frame, "test", EVAL_COLUMNS + TRIGGER_COLUMNS)
    tables = exact_budget_tables(registry_from_args(args), test)
    write_result(args.out_dir, "exact_budget_tables", tables, "Exact retrieval budgets", report_lines(tables))


if __name__ == "__main__":
    main()
