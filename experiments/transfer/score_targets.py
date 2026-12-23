"""Table 4, Tables 17-18, Tables H.1-H.2 and Appendix H.1: frozen source-router scores on every target's router texts.

Routers are given as ``name=checkpoint`` (default: BeneRAG and the common F-C router, seed 42, from the router
checkpoint directory). For the five-seed summary add the other BeneRAG seeds, e.g. ``--router benerag_s43=<ckpt>``.
The question-only routers are not scored here (their source test scores apply to every target). Before scoring, each
checkpoint scores the first ``--gate`` source test texts again and must match its source test score file
(``--gate-scores name=csv``; default for benerag / fc: the router score files) within ``--gate-tol``.

Inputs:  target frames (build_target_frames.py), router checkpoints (train_router.py --save-ckpt)
Outputs: <out-dir>/<target>_test.csv (qid + one column per router; columns are added to an existing file)

Example:
    python experiments/transfer/score_targets.py --device cuda:0
    python experiments/transfer/score_targets.py --router benerag_s43=outputs/router/checkpoints/benerag_s43.pt \
        --gate-scores benerag_s43=outputs/router/scores/benerag_s43_test.csv --device cpu
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from benerag.io import read_scores, read_table
from benerag.paths import checkpoint_path, run_stem, score_file, transfer_dir
from benerag.transfer.scoring import TARGET_ROUTERS, score_texts, write_score_file
from benerag.transfer.targets import SOURCE, TARGETS


def named_paths(values: list[str]) -> dict[str, Path]:
    """``name=path`` arguments as a dict."""
    return {name: Path(path) for name, path in (v.split("=", 1) for v in values)}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", action="append", default=[], help="name=checkpoint (repeatable)")
    ap.add_argument("--gate-scores", action="append", default=[], help="name=source test score CSV of the router")
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--frames-dir", default=str(transfer_dir("targets")))
    ap.add_argument("--out-dir", default=str(transfer_dir("scores")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gate", type=int, default=64, help="source rows re-scored as a loader check (0: off)")
    ap.add_argument("--gate-tol", type=float, default=1e-5)
    return ap.parse_args()


def loader_gate(name: str, checkpoint: Path, scores_csv: Path | None, args: argparse.Namespace) -> None:
    """Score the first source test texts and compare them with the router's source test score file."""
    if not args.gate or scores_csv is None:
        return
    source = read_table(Path(args.frames_dir) / f"{SOURCE}_test.parquet", columns=["qid", "text"]).head(args.gate)
    got = score_texts(checkpoint, source["text"].tolist(), args.device, args.batch_size)
    diff = float(np.abs(got - read_scores(scores_csv, source["qid"])).max())
    print(f"gate {name}: max |diff| {diff:.2e} on {len(source)} source rows")
    if diff > args.gate_tol:
        raise SystemExit(f"loader gate failed for {name}: {diff:.2e} > {args.gate_tol}")


def main() -> None:
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    routers = named_paths(args.router) or {r: checkpoint_path(run_stem(r)) for r in TARGET_ROUTERS}
    gates = {**{r: score_file(run_stem(r), "test") for r in TARGET_ROUTERS}, **named_paths(args.gate_scores)}
    frames = {
        t: read_table(Path(args.frames_dir) / f"{t}_test.parquet", columns=["qid", "text"])
        for t in args.targets.split(",")
        if t
    }
    for name, checkpoint in routers.items():
        loader_gate(name, checkpoint, gates.get(name), args)
        for target, frame in frames.items():
            scores = score_texts(checkpoint, frame["text"].tolist(), args.device, args.batch_size)
            write_score_file(Path(args.out_dir) / f"{target}_test.csv", frame["qid"], {name: scores})
            print(f"{name} -> {target}: {len(scores)} rows")


if __name__ == "__main__":
    main()
