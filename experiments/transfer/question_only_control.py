"""Appendix H.2 (matched-loss control): BeneRAG minus the weighted question-only router on the six transfer targets.

Weighted Q-B is the BeneRAG objective trained on the question line only, so its source test scores apply to every
target. Both routers retrieve for their own top 50% of the questions (seed-42 tie breaking as in the 30/50/70%
comparisons); the F1 differences of the six targets, which share the 10,000 test questions, are bootstrapped over
questions with shared replicates. Appendix H.2 reports their range and the count of CIs above zero.

Inputs:  target frames and scores (benerag column), seed-42 source test scores of qb_weighted
Outputs: <out-dir>/question_only_control.json (unrounded) and question_only_control.md

Example:
    python experiments/transfer/question_only_control.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import read_scores, read_table, write_json
from benerag.paths import canonical_split_path, run_stem, score_file, transfer_dir
from benerag.policy import budget_label
from benerag.stats import paired_bootstrap_ci
from benerag.transfer.budgets import budget_differences, ci_counts
from benerag.transfer.report import table, with_ci
from benerag.transfer.scoring import read_score_column
from benerag.transfer.targets import LABELS, TARGETS, canonical_qids

BUDGET = 0.5


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frames-dir", default=str(transfer_dir("targets")))
    ap.add_argument("--scores-dir", default=str(transfer_dir("scores")))
    ap.add_argument("--qb-weighted-test", default=str(score_file(run_stem("qb_weighted"), "test")))
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    qids = canonical_qids(args.split, "test")
    question_only = read_scores(args.qb_weighted_test, qids)
    diffs = {}
    for name in TARGETS:
        frame = read_table(Path(args.frames_dir) / f"{name}_test.parquet").set_index("qid").reindex(qids)
        scores = read_score_column(Path(args.scores_dir) / f"{name}_test.csv", "benerag", qids)
        diffs[name] = budget_differences(frame["llm_f1"].to_numpy(float), frame["rag_f1"].to_numpy(float), scores,
                                         question_only, budgets=(BUDGET,))[budget_label(BUDGET)]
    results = paired_bootstrap_ci(diffs)
    counts = ci_counts(results.values())
    out = Path(args.out_dir)
    write_json(out / "question_only_control.json", {"budget": BUDGET, "targets": results, "counts": counts})
    rows = [[LABELS[n], with_ci(r["mean"], r["ci95"])] for n, r in results.items()]
    lines = ["# BeneRAG minus weighted Q-B at the exact 50% budget", "", *table(["Target", budget_label(BUDGET)], rows), "",
             f"Targets with the CI above zero: {counts['ci_above_zero']} of {counts['of']}."]
    (out / "question_only_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'question_only_control.json'}")


if __name__ == "__main__":
    main()
