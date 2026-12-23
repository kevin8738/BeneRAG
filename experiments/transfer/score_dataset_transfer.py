"""Table 2 (transfer rows), Table H.3 and Appendix H.7: frozen source-router scores on the dataset-transfer frames.

Routers are ``name=checkpoint`` (default: BeneRAG, unweighted F-B and F-C, seed 42). Every frame row of TriviaQA, NQ
and MuSiQue-Ans is scored, in frame order.

Inputs:  <data>/transfer/suite/<dataset>/frame.parquet (build_suite_frames.py), router checkpoints
Outputs: <out-dir>/<dataset>.csv (qid + one column per router)

Example:
    python experiments/transfer/score_dataset_transfer.py --device cuda:0
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from benerag.io import read_table
from benerag.paths import checkpoint_path, data_path, run_stem, transfer_dir
from benerag.transfer.datasets import DATASETS, ROUTER_COLUMNS
from benerag.transfer.scoring import score_texts, write_score_file


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", action="append", default=[], help="name=checkpoint (repeatable)")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument(
        "--datasets-dir",
        default=str(data_path("transfer", "suite")),
        help="holds <dataset>/frame.parquet (experiments/data/build_suite_frames.py)",
    )
    ap.add_argument("--out-dir", default=str(transfer_dir("dataset_scores")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    routers = {n: Path(p) for n, p in (v.split("=", 1) for v in args.router)} or {
        r: checkpoint_path(run_stem(r)) for r in ROUTER_COLUMNS.values()
    }
    for dataset in [d for d in args.datasets.split(",") if d]:
        frame = read_table(Path(args.datasets_dir) / dataset / "frame.parquet", columns=["qid", "text"])
        for name, checkpoint in routers.items():
            scores = score_texts(checkpoint, frame["text"].tolist(), args.device, args.batch_size)
            write_score_file(Path(args.out_dir) / f"{dataset}.csv", frame["qid"], {name: scores})
            print(f"{name} -> {dataset}: {len(scores)} rows")


if __name__ == "__main__":
    main()
