"""Table 18 and Appendix H.2 text: target-observation controls and threshold recalibration of frozen BeneRAG.

Panel (a): question-only Q-B vs BeneRAG at exactly 50% retrieval on each target, and the frozen threshold on the
8,000-question evaluation splits. Panel (b): BeneRAG's threshold re-selected by U_call on 2,000 target-labelled
questions (grid 0.02..0.97), averaged over 50 random partitions. The text reports BeneRAG minus Q-B at 50% and the
change of Delta F1 / Delta U_call from the frozen to the recalibrated threshold.

Inputs:  target frames and scores, seed-42 source scores (qb test, benerag val) and the canonical frame and split
Outputs: <out-dir>/threshold_calibration.json (unrounded) and threshold_calibration.md

Example:
    python experiments/transfer/threshold_calibration.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.analysis.reporting import write_report
from benerag.io import read_scores, read_table
from benerag.paths import canonical_frame_path, canonical_split_path, run_stem, score_file, transfer_dir
from benerag.policy import source_threshold
from benerag.transfer.recalibration import calibration_study
from benerag.transfer.report import num, signed, table
from benerag.transfer.scoring import read_score_column
from benerag.transfer.targets import LABELS, TARGETS, canonical_qids


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--frames-dir", default=str(transfer_dir("targets")))
    ap.add_argument("--scores-dir", default=str(transfer_dir("scores")))
    ap.add_argument("--qb-test", default=str(score_file(run_stem("qb"), "test")))
    ap.add_argument("--benerag-val", default=str(score_file(run_stem("benerag"), "val")))
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    qids = canonical_qids(args.split, "test")
    tau = source_threshold(args.frame, args.split, args.benerag_val)
    question_only = read_scores(args.qb_test, qids)
    results = {}
    for name in TARGETS:
        frame = read_table(Path(args.frames_dir) / f"{name}_test.parquet").set_index("qid").reindex(qids)
        scores = read_score_column(Path(args.scores_dir) / f"{name}_test.csv", "benerag", qids)
        results[name] = calibration_study(
            scores, question_only, frame["llm_f1"].to_numpy(float), frame["rag_f1"].to_numpy(float), tau
        )
    rows = [
        [
            LABELS[n],
            num(r["F1@RR50_Q"]),
            num(r["F1@RR50_F"]),
            signed(r["F1@RR50_F"] - r["F1@RR50_Q"]),
            signed(r["fix_dF1_mean"]),
            signed(r["fix_dU_mean"]),
            num(r["f1_mean"]),
            num(r["rr_mean"], 3),
            signed(r["dF1_mean"]),
            signed(r["dU_mean"]),
            signed(r["recalibration_change_dF1"]),
            signed(r["recalibration_change_dU"]),
        ]
        for n, r in results.items()
    ]
    lines = [
        "# Target observations and threshold recalibration (Table 18)",
        "",
        *table(
            [
                "Target",
                "Q-B F1@50%",
                "BeneRAG F1@50%",
                "BeneRAG - Q-B",
                "frozen dF1",
                "frozen dU",
                "recal F1",
                "recal RR",
                "recal dF1",
                "recal dU",
                "recal - frozen dF1",
                "recal - frozen dU",
            ],
            rows,
        ),
    ]
    path = write_report(args.out_dir, "threshold_calibration", {"tau_source": tau, "targets": results}, lines)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
