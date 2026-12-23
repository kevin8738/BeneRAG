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
from benerag.analysis.sources import add_error_arguments
from benerag.io import read_scores, write_json
from benerag.paths import (
    errors_dir,
)
from benerag.policy import router_threshold
from benerag.router.frame import canonical_qids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_error_arguments(ap)
    ap.add_argument("--out", type=Path, default=errors_dir("demo_cases.json"))
    args = ap.parse_args()
    args.tau = router_threshold(args.tau, args.frame, args.split, args.val_scores, args.score_column)
    qids = canonical_qids(args.split)
    rows = source_rows(args.branch_outputs, args.frame, qids)
    rows = rows.rename(columns={"llm_f1": "y0", "rag_f1": "y1"})
    rows["score"] = read_scores(args.scores, qids, args.score_column)
    cases = select_demo_cases(rows, args.tau)
    write_json(args.out, {"tau": args.tau, "cases": cases})
    for name, case in cases.items():
        print(f"{name}: {case.get('qid')} ({case['rule']}; {case['eligible_in_dataset']} eligible in dataset)")


if __name__ == "__main__":
    main()
