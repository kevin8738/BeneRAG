"""Appendix D.3 (Rowen paragraph), Tables D.1 and 15: Rowen consistency generations on the source generator.

  prepare   test questions (order, qid, dataset, split, question) in the order of the merged branch outputs (CPU)
  generate  the four Rowen stages for the batches of one shard (batch b = rows 12b .. 12b+11, shard = b % n,
            torch.manual_seed(42 + b) per batch); resumable at batch level (GPU)

Inputs:  --merged merged branch outputs; --split-file canonical split
Outputs: --out-dir rowen_questions_test.csv (prepare); rowen_shard<shard>of<n>_<worker>.jsonl (generate)

Examples:
  python experiments/baselines/rowen_generate.py prepare
  python experiments/baselines/rowen_generate.py generate --shard 0 --num-shards 2 --worker a --device cuda:0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from benerag.baselines import rowen
from benerag.baselines.generator import SEED_BASE
from benerag.io import append_records, expand_paths, read_records, read_table, write_table
from benerag.paths import baselines_dir, canonical_split_path, merged_branch_outputs_path
from benerag.router.frame import split_questions

OUT = baselines_dir("rowen")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--merged", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--split-file", type=Path, default=canonical_split_path())
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--worker", default="w0")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke runs)")
    return ap.parse_args()


def questions_path(args: argparse.Namespace) -> Path:
    return args.out_dir / "rowen_questions_test.csv"


def prepare(args: argparse.Namespace) -> None:
    questions = split_questions(args.merged, args.split_file, "test")
    questions.insert(0, "order", np.arange(len(questions)))
    questions.insert(3, "split", "test")
    write_table(questions_path(args), questions[["order", "qid", "dataset", "split", "question"]])
    print(f"{len(questions)} test questions -> {questions_path(args)}")


def generate(args: argparse.Namespace) -> None:
    import torch

    rows = read_table(questions_path(args), keep_default_na=False).sort_values("order").reset_index(drop=True)
    rows = rows.head(args.limit) if args.limit else rows
    out_path = args.out_dir / f"rowen_shard{args.shard}of{args.num_shards}_{args.worker}.jsonl"
    done = set(read_records(expand_paths([args.out_dir / "rowen_shard*.jsonl"])))
    size = rowen.BATCH_SIZE
    batches = [
        b
        for b in rowen.batch_indices(len(rows), args.shard, args.num_shards)
        if not set(rows["qid"].iloc[b * size : (b + 1) * size]) <= done
    ]
    generator = rowen.RowenGenerator(args.device)
    gpu = torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else "cpu"
    for b in batches:
        batch = rows.iloc[b * size : (b + 1) * size]
        torch.manual_seed(SEED_BASE + b)
        start = time.time()
        results = rowen.rowen_batch(generator, [str(q) for q in batch["question"]])
        seconds = round(time.time() - start, 3)
        meta = {
            "batch": b,
            "seed": SEED_BASE + b,
            "batch_size": len(batch),
            "batch_seconds": seconds,
            "worker": args.worker,
            "device": args.device,
            "gpu_name": gpu,
        }
        append_records(
            out_path,
            [
                {"qid": row.qid, "dataset": row.dataset, "split": row.split, **result, **meta}
                for row, result in zip(batch.itertuples(index=False), results, strict=True)
            ],
        )
        print(f"batch {b}: {seconds:.1f}s for {len(batch)} questions")


COMMANDS = {"prepare": prepare, "generate": generate}


def main() -> None:
    args = parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
