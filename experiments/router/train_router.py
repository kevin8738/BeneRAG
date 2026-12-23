"""Eq. (5) and Appendix C.1: train one router estimator on a router frame and write its validation / test scores.

Estimators (``benerag.router.train``): benerag (BeneRAG), fb (F-B), fc (F-C), qb (Q-B), qc (Q-C) and qb_weighted
(weighted Q-B, Appendix H.2); their score files feed every learned row of Section 4 and Appendices D-I. Every run
uses the recipe of Appendix C.1 (2 epochs, batch 32). --eps sets the benefit margin (Table 14), --text-variant the
input fields (Table 11), --split-map the document-disjoint split (Appendix E.2) and --frame a K-sample frame
(Table 13) or a protocol frame (Section 4.4); --seed 42-46 gives the five-seed runs.

Reads:  a router frame (--frame) and optionally a qid, split CSV (--split-map).
Writes: <out-dir>/<stem>_val.csv, <stem>_test.csv (qid, score), <stem>.json (run record); --save-ckpt adds <stem>.pt.

Examples:
    python experiments/router/train_router.py --estimator benerag --seed 42 --device cuda:0 --save-ckpt
    python experiments/router/train_router.py --estimator qb --seed 43 --device cuda:0
    python experiments/router/train_router.py --estimator benerag --eps 0.10 --tag eps0.10
    python experiments/router/train_router.py --estimator benerag --text-variant qs --tag txt-qs
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd

from benerag.io import read_table, sha256_file, write_json
from benerag.labels import BENEFIT_EPS, WEIGHT_FLOOR
from benerag.paths import canonical_frame_path, checkpoints_dir, run_stem, scores_dir
from benerag.router import REFERENCE_SEED
from benerag.router.score import write_run_scores
from benerag.router.serialize import TEXT_VARIANTS
from benerag.router.train import ESTIMATORS, TrainConfig, train_router

log = logging.getLogger("train_router")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimator", required=True, choices=sorted(ESTIMATORS))
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--seed", type=int, default=REFERENCE_SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eps", type=float, default=BENEFIT_EPS, help="benefit-label margin (weight floor stays 0.05)")
    ap.add_argument("--text-variant", choices=sorted(TEXT_VARIANTS), help="override the estimator's input text")
    ap.add_argument("--split-map", help="CSV with qid, split replacing the frame's split column")
    ap.add_argument("--tag", default="", help="variant name added to the output stem")
    ap.add_argument("--out-dir", default=str(scores_dir()))
    ap.add_argument(
        "--save-ckpt",
        nargs="?",
        const="",
        default=None,
        help="save the trained router; without a value the path is <checkpoints>/<stem>.pt",
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def load_frame(args: argparse.Namespace) -> pd.DataFrame:
    """Frame with an optional replaced split."""
    frame = read_table(args.frame)
    if args.split_map:
        split = read_table(args.split_map).set_index("qid")["split"]
        frame["split"] = frame["qid"].map(split)
        if frame["split"].isna().any():
            raise SystemExit(f"split map misses {int(frame['split'].isna().sum())} frame qids")
    return frame


def run_record(args: argparse.Namespace, config: TrainConfig, result, seconds: float, paths: list[Path]) -> dict:
    """Settings, environment, inputs and outputs of one training run."""
    import torch
    import transformers

    estimator = ESTIMATORS[args.estimator]
    gpu = torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "cpu"
    record = {
        "estimator": estimator.name,
        "description": estimator.description,
        "seed": args.seed,
        "eps": args.eps,
        "text_variant": args.text_variant or estimator.text_variant,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "device": args.device,
        "gpu": gpu,
        "seconds": round(seconds, 1),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": sys.version.split()[0],
        "frame_sha256": sha256_file(args.frame),
        "split_map": args.split_map,
        "n_val": len(result.val_frame),
        "n_test": len(result.test_frame),
        "scores_sha256": {p.name: sha256_file(p) for p in paths},
    }
    if estimator.weighted:
        record["weight_floor"] = WEIGHT_FLOOR
    return record


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    stem = run_stem(args.estimator, args.seed, args.tag)
    out_dir = Path(args.out_dir)
    record_path = out_dir / f"{stem}.json"
    targets = [out_dir / f"{stem}_val.csv", out_dir / f"{stem}_test.csv", record_path]
    ckpt = None
    if args.save_ckpt is not None:
        ckpt = Path(args.save_ckpt) if args.save_ckpt else checkpoints_dir() / f"{stem}.pt"
        targets.append(ckpt)
    existing = [str(p) for p in targets if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {existing}; pass --overwrite")
    frame = load_frame(args)
    config = TrainConfig(seed=args.seed)
    start = time.time()
    result = train_router(
        frame,
        ESTIMATORS[args.estimator],
        config,
        args.device,
        eps=args.eps,
        text_variant=args.text_variant,
        checkpoint_path=ckpt,
        tag=stem,
    )
    paths = write_run_scores(out_dir, stem, result.val_frame, result.val_scores, result.test_frame, result.test_scores)
    write_json(record_path, run_record(args, config, result, time.time() - start, paths))
    log.info("%s done -> %s", stem, out_dir)


if __name__ == "__main__":
    main()
