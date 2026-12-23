"""Appendix I.2, Figure 5 data and Section 5 (paragraph 3): missed-benefit rate by sample agreement x confidence (CPU).

Computes the cell rates, cell shares and counts of no-retrieval sample agreement x verbalized confidence, the
harmful-invocation rate by agreement level and the per-dataset missed / harmful / retrieval rates of the frozen
router on the test split. Figure 5 is drawn from this file by ``experiments/figures/failure_map.py``.

Inputs:  --branch-outputs merged branch outputs; --frame canonical router frame; --split canonical split;
         --scores BeneRAG seed-42 test scores; --val-scores (threshold rule of Appendix C.2) or --tau
Outputs: --out failure_map_stats.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.analysis.error_taxonomy import source_rows
from benerag.analysis.errors import failure_map_stats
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
    ap.add_argument("--out", type=Path, default=errors_dir("failure_map_stats.json"))
    args = ap.parse_args()
    args.tau = router_threshold(args.tau, args.frame, args.split, args.val_scores, args.score_column)
    qids = canonical_qids(args.split)
    rows = source_rows(args.branch_outputs, args.frame, qids, ["qid", "dataset", "llm_f1", "rag_f1"])
    use = read_scores(args.scores, qids, args.score_column) > args.tau
    stats = failure_map_stats(rows.agreement, rows.conf, use, rows.llm_f1.to_numpy(float),
                              rows.rag_f1.to_numpy(float), rows.dataset)
    write_json(args.out, {**stats, "tau": args.tau})
    print(f"harmful {stats['harmful']}, missed {stats['missed']}; unanimous & conf >= .75: "
          f"{stats['unanimous_high_share']:.2f}% of questions, missed rate {stats['unanimous_high_miss']:.2f}% -> "
          f"{args.out}")


if __name__ == "__main__":
    main()
