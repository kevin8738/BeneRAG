"""Table 22 (Appendix I.3): qualitative cases (correct skip, correct invocation, missed benefit, harmful invocation).

Each case keeps its preferred question when that question satisfies the case definition under the frozen router
(tau* = 0.57), otherwise it takes the first eligible question (sorted qid) of the same dataset; the rule is fixed in
advance so the examples are not hand-picked.

Inputs:  --branch-outputs merged branch outputs; --frame canonical router frame; --split canonical split;
         --scores BeneRAG seed-42 test scores; --val-scores (threshold rule of Appendix C.2) or --tau
Outputs: --out demo_cases.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.analysis.error_taxonomy import source_rows
from benerag.analysis.errors import select_demo_cases
from benerag.io import read_scores, read_table, write_json
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    errors_dir,
    merged_branch_outputs_path,
    run_stem,
    score_file,
    scores_dir,
)
from benerag.policy import router_threshold


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch-outputs", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--split", type=Path, default=canonical_split_path())
    ap.add_argument("--scores", type=Path, default=scores_dir() / "benerag_s42_test.csv")
    ap.add_argument("--score-column", default="score")
    ap.add_argument("--tau", type=float, default=None, help="router threshold (default: the paper rule on --val-scores)")
    ap.add_argument("--val-scores", type=Path, default=score_file(run_stem("benerag"), "val"))
    ap.add_argument("--out", type=Path, default=errors_dir("demo_cases.json"))
    args = ap.parse_args()
    args.tau = router_threshold(args.tau, args.frame, args.split, args.val_scores, args.score_column)
    split = read_table(args.split)
    qids = split.loc[split.split.eq("test"), "qid"].tolist()
    rows = source_rows(args.branch_outputs, args.frame, qids)
    rows = rows.rename(columns={"llm_f1": "y0", "rag_f1": "y1"})
    rows["score"] = read_scores(args.scores, qids, args.score_column)
    cases = select_demo_cases(rows, args.tau)
    write_json(args.out, {"tau": args.tau, "cases": cases})
    for name, case in cases.items():
        print(f"{name}: {case.get('qid')} ({case['rule']}; {case['eligible_in_dataset']} eligible in dataset)")


if __name__ == "__main__":
    main()
