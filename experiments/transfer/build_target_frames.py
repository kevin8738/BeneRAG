"""Table 4, Tables 17-18 and Appendix H.1: router texts (unified-parser confidence) and branch F1 of the source and the
six transfer targets on the canonical test questions.

Inputs:  canonical split and source router frame; source merged branch outputs (questions, reference aliases)
         target outputs: <observations>/<target>_{llm,conf,rag}.jsonl (generate_branches.py --generator
         llama|phi|exaone, generate_api_observations.py) and the Qwen2.5-7B-Instruct branch shards in --qwen25-raw-dir
         (generate_branches.py --generator qwen25_7b)
Outputs: <out-dir>/<target>_test.parquet (source and targets; qid, dataset, text, llm_f1, rag_f1)

Example:
    python experiments/transfer/build_target_frames.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import write_table
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    merged_branch_outputs_path,
    observations_dir,
    qwen25_raw_dir,
    transfer_dir,
)
from benerag.transfer.targets import SOURCE, TARGETS, SourceQuestions, build_target_frame, canonical_qids, source_frame


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frame", default=str(canonical_frame_path()), help="source router frame")
    ap.add_argument("--branch-outputs", default=str(merged_branch_outputs_path()), help="source questions and gold")
    ap.add_argument("--observations", default=str(observations_dir()), help="outputs of the observation targets")
    ap.add_argument(
        "--qwen25-raw-dir",
        default=str(qwen25_raw_dir()),
        help="branch shards of Qwen2.5-7B-Instruct (generate_branches.py --generator qwen25_7b)",
    )
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--out-dir", default=str(transfer_dir("targets")))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    qids = canonical_qids(args.split, "test")
    questions = SourceQuestions.from_branch_outputs(args.branch_outputs)
    directories = {"observations": args.observations, "branches": args.qwen25_raw_dir}
    write_table(out_dir / f"{SOURCE}_test.parquet", source_frame(args.frame, qids))
    for name in [t for t in args.targets.split(",") if t]:
        frame = build_target_frame(TARGETS[name], qids, questions, directories)
        write_table(out_dir / f"{name}_test.parquet", frame)
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
