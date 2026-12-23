"""Appendix D.3 (SKR paragraph), Tables D.1 and D.2: train the SKR self-knowledge classifier (GPU, about 7 minutes).

Labels from the cached branches' exact match (both-wrong training pairs discarded), bert-base-uncased on the question
alone, 10 epochs, final epoch kept, threshold on validation U_call over 198 interior grid points. Every epoch is
checkpointed; ``--resume`` continues after an interruption.

Inputs:  --frame canonical router frame (questions, splits, branch EM and F1)
Outputs: --out-dir skr_{val,test}.csv (qid, score = P(retrieve)), skr_selection.json (tau, label counts,
         configuration), checkpoint_epoch_XX.pt

Examples:
  python experiments/baselines/skr_train.py --device cuda:0
  python experiments/baselines/skr_train.py --device cpu --smoke 16 --epochs 1   # code-path check only
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from benerag.baselines import skr
from benerag.baselines.registry import decision_rule
from benerag.io import read_table, write_json, write_scores
from benerag.paths import baselines_dir, canonical_frame_path
from benerag.router.frame import baseline_frame

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=baselines_dir("skr"))
    ap.add_argument("--epochs", type=int, default=skr.TrainConfig.epochs, help="fewer epochs: code-path check only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="N random rows per split (code-path check)")
    ap.add_argument("--local-files-only", action="store_true")
    return ap.parse_args()


def load_splits(frame_path: Path, smoke: int) -> dict[str, pd.DataFrame]:
    """Labelled train (both-wrong pairs dropped), validation and test rows."""
    frame = skr.build_labels(baseline_frame(read_table(frame_path)))
    if smoke:
        parts = [frame[frame["split"] == s] for s in SPLITS]
        frame = pd.concat([p.sample(n=min(smoke, len(p)), random_state=skr.SEED) for p in parts]).sort_index()
    splits = {s: frame[frame["split"] == s] for s in SPLITS}
    splits["train_full"] = splits["train"]
    splits["train"] = splits["train"][~splits["train"]["discard"]]
    return {name: part.reset_index(drop=True) for name, part in splits.items()}


def train(args: argparse.Namespace, splits: dict[str, pd.DataFrame], config: skr.TrainConfig) -> skr.SKRTrainer:
    """Train (or resume) the classifier and checkpoint every epoch."""
    trainer = skr.SKRTrainer(config, args.device, args.local_files_only)
    for name in SPLITS:
        trainer.add_split(name, splits[name]["question"].tolist(), splits[name]["skr_positive"].to_numpy())
    optimizer = skr.make_optimizer(trainer.model, config)
    checkpoints = sorted(args.out_dir.glob("checkpoint_epoch_*.pt"))
    first, prior = 0, 0.0
    if checkpoints and args.resume:
        first, prior = skr.load_checkpoint(checkpoints[-1], trainer.model, optimizer, trainer.cuda)
    elif checkpoints:
        raise SystemExit(f"{args.out_dir} has checkpoints; pass --resume")
    start = time.time()

    def checkpoint(epoch: int) -> None:
        skr.save_checkpoint(
            args.out_dir / f"checkpoint_epoch_{epoch:02d}.pt",
            trainer.model,
            optimizer,
            epoch,
            prior + time.time() - start,
            trainer.cuda,
        )

    trainer.train(optimizer, range(first, config.epochs), print, checkpoint)
    return trainer


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = skr.TrainConfig(epochs=args.epochs)
    splits = load_splits(args.frame, args.smoke)
    trainer = train(args, splits, config)
    val_scores, test_scores = trainer.predict("val"), trainer.predict("test")
    val = splits["val"]
    tau = decision_rule("skr").select(val_scores, val["llm_f1"], val["rag_f1"])
    write_scores(args.out_dir / "skr_val.csv", val["qid"], val_scores)
    write_scores(args.out_dir / "skr_test.csv", splits["test"]["qid"], test_scores)
    write_json(
        args.out_dir / "skr_selection.json",
        {
            "tau": tau,
            "label_counts": skr.label_counts(splits["train_full"]),
            "config": asdict(config),
            "device": args.device,
            "smoke_rows_per_split": args.smoke,
        },
    )
    print(f"SKR tau {tau:.10f}; kept {len(splits['train'])} of {len(splits['train_full'])} training questions")


if __name__ == "__main__":
    main()
