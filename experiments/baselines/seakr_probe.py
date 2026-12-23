"""Appendix D.3 (SeaKR paragraph), Tables D.1 and 15: SeaKR uncertainty probes on the source generator.

  prepare   test questions (idx, qid, dataset, question) in the order of the merged branch outputs (CPU)
  generate  probe the questions of the given shards (shard = idx % 40), one question at a time, seed 42 + idx;
            resumable: questions already in any file of a shard are skipped (GPU)
  merge     one record per test question, in input order, plus a manifest (CPU)

Inputs:  --merged merged branch outputs; --split-file canonical split
Outputs: --out-dir seakr_inputs_test.csv (prepare); parts/seakr_test_s<shard>_<worker>.jsonl (generate);
         seakr_probes_test.jsonl and seakr_merge_manifest.json (merge)

Examples:
  python experiments/baselines/seakr_probe.py prepare
  python experiments/baselines/seakr_probe.py generate --shards 0-19 --worker a --device cuda:0
  python experiments/baselines/seakr_probe.py merge
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.baselines import seakr
from benerag.baselines.generator import SEED_BASE
from benerag.io import (
    append_records,
    iter_complete_records,
    read_records,
    read_table,
    sha256_file,
    write_json,
    write_jsonl,
    write_table,
)
from benerag.paths import baselines_dir, canonical_split_path, merged_branch_outputs_path
from benerag.router.frame import split_questions

OUT = baselines_dir("seakr")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--merged", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--split-file", type=Path, default=canonical_split_path())
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--shards", default="all", help="'all', '0-19' or '0,5,7'")
    ap.add_argument("--worker", default="w0")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="stop after probing this many questions")
    ap.add_argument("--allow-identical-duplicates", action="store_true")
    return ap.parse_args()


def inputs_path(args: argparse.Namespace) -> Path:
    return args.out_dir / "seakr_inputs_test.csv"


def part_path(args: argparse.Namespace, shard: int) -> Path:
    return args.out_dir / "parts" / f"seakr_test_s{shard:02d}_{args.worker}.jsonl"


def prepare(args: argparse.Namespace) -> None:
    questions = split_questions(args.merged, args.split_file, "test")
    questions.insert(0, "idx", np.arange(len(questions)))
    write_table(inputs_path(args), questions)
    print(f"{len(questions)} test questions -> {inputs_path(args)}")


def done_qids(args: argparse.Namespace, shard: int) -> set[str]:
    return set(read_records(sorted((args.out_dir / "parts").glob(f"seakr_test_s{shard:02d}_*.jsonl"))))


def generate(args: argparse.Namespace) -> None:
    questions = read_table(inputs_path(args), keep_default_na=False)
    probe = seakr.SeaKRProbe(args.device)
    probed, start = 0, time.time()
    for shard in seakr.parse_shards(args.shards, seakr.NUM_TEST_SHARDS):
        rows = questions[questions["idx"] % seakr.NUM_TEST_SHARDS == shard]
        todo = rows[~rows["qid"].isin(done_qids(args, shard))]
        for row in todo.itertuples(index=False):
            if args.limit and probed >= args.limit:
                return
            result = probe.run(str(row.question), SEED_BASE + int(row.idx))
            append_records(
                part_path(args, shard), [seakr.probe_record(row.qid, row.idx, row.dataset, result, shard, args.worker)]
            )
            probed += 1
        print(f"shard {shard:02d}: {len(todo)} probes ({(time.time() - start) / max(probed, 1):.2f} s/question)")


def merge(args: argparse.Namespace) -> None:
    questions = read_table(inputs_path(args), keep_default_na=False)
    files = sorted((args.out_dir / "parts").glob("seakr_test_s*_*.jsonl"))
    by_file = [list(iter_complete_records(path)) for path in files]
    merged, duplicates = seakr.merge_probe_records(by_file, questions["qid"].tolist(), args.allow_identical_duplicates)
    out = write_jsonl(args.out_dir / "seakr_probes_test.jsonl", merged)
    u = np.array([r["base_uncertainty"] for r in merged])
    write_json(
        args.out_dir / "seakr_merge_manifest.json",
        {
            "n": len(merged),
            "duplicates_dropped": duplicates,
            "files": {p.name: sha256_file(p) for p in files},
            "merged_sha256": sha256_file(out),
            "delta": seakr.UNCERTAINTY_DELTA,
            "rr_at_delta": float((u > seakr.UNCERTAINTY_DELTA).mean()),
            "rows_by_worker": pd.Series([r["worker"] for r in merged]).value_counts().to_dict(),
        },
    )
    print(f"merged {len(merged)} probes -> {out}")


COMMANDS = {"prepare": prepare, "generate": generate, "merge": merge}


def main() -> None:
    args = parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
