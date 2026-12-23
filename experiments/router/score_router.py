"""Eq. (5) with a frozen checkpoint: score the observation texts of a router frame and write a qid, score CSV.

Rescores a released or saved router (e.g. ``benerag_s42.pt``) to obtain the score files the evaluation scripts read.
Texts are scored in frame order with batches of 64 (the prediction batch of training), so batch padding matches the
scores written at training time.

Reads:  a router checkpoint (--ckpt) and a router frame (--frame).
Writes: the score CSV (--out) and a JSON record next to it (checkpoint hash, frame, split, input variant, rows).

Examples:
    python experiments/router/score_router.py --ckpt outputs/router/checkpoints/benerag_s42.pt --split test \
        --out outputs/router/scores/benerag_s42_test.csv
    python experiments/router/score_router.py --ckpt outputs/router/checkpoints/qb_s42.pt --split val \
        --text-variant question --out outputs/router/scores/qb_s42_val.csv
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from benerag.io import read_table, sha256_file, write_json, write_scores
from benerag.paths import canonical_frame_path
from benerag.router.score import CheckpointScorer
from benerag.router.serialize import TEXT_VARIANTS

log = logging.getLogger("score_router")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", help="score only rows of this split (frame order kept)")
    ap.add_argument(
        "--text-variant",
        choices=sorted(TEXT_VARIANTS),
        help="override checkpoint input fields (use question for renamed legacy Q-B / Q-C)",
    )
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    frame = read_table(args.frame, columns=["qid", "split", "text"])
    if args.split:
        frame = frame[frame["split"] == args.split].reset_index(drop=True)
    scorer = CheckpointScorer(args.ckpt, args.device, text_variant=args.text_variant)
    out = write_scores(args.out, frame["qid"], scorer.score_texts(frame["text"].tolist()))
    write_json(
        Path(out).with_suffix(".json"),
        {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": sha256_file(args.ckpt),
            "frame": str(args.frame),
            "split": args.split,
            "text_variant": scorer.text_variant,
            "rows": len(frame),
            "device": args.device,
            "batch_size": scorer.batch_size,
        },
    )
    log.info("%d rows -> %s", len(frame), out)


if __name__ == "__main__":
    main()
