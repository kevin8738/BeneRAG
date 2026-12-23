"""Appendix D.3 (Adaptive-RAG paragraph), Tables D.1 and D.2: train the two-branch Adaptive-RAG classifier (GPU).

One T5-Large run per epoch setting (15, 20, 25, 30, 35) on the 1,200-question training sample; each run's validation /
test P(retrieve) is kept on disk (runs resume from the .npy files). The setting with the highest validation accuracy
is selected (ties to fewer epochs) and its threshold is the first maximizer of validation U_call over 0.02 .. 0.97.

Inputs:  --frame canonical router frame (questions, splits, branch EM and F1)
Outputs: --out-dir adaptive_rag_selected_{val,test}.csv (qid, score), adaptive_rag_selection.json (epochs, tau),
         adaptive_rag_e{E}_{val,test}.csv, adaptive_rag_e{E}_{val,test}_prob.npy, adaptive_rag_e{E}.json and,
         with --save-checkpoints, ckpt_e{E}/

Examples:
  python experiments/baselines/adaptive_rag_train.py --device cuda:0 --save-checkpoints
  python experiments/baselines/adaptive_rag_train.py --device cpu --smoke-n 8 --epochs 1   # code-path check only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.baselines import adaptive_rag
from benerag.baselines.registry import decision_rule
from benerag.io import read_json, read_table, write_json, write_scores
from benerag.paths import baselines_dir, canonical_frame_path
from benerag.router.frame import baseline_frame


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=baselines_dir("adaptive_rag"))
    ap.add_argument(
        "--epochs",
        type=int,
        nargs="+",
        default=list(adaptive_rag.EPOCH_SETTINGS),
        help="epoch settings (other values: code-path check only)",
    )
    ap.add_argument("--smoke-n", type=int, default=0, help="first N train / val / test rows only (code-path check)")
    ap.add_argument("--save-checkpoints", action="store_true")
    return ap.parse_args()


def load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Training sample, validation and test rows with the retrieve labels."""
    frame = baseline_frame(read_table(args.frame))
    frame["adarag_label"] = adaptive_rag.retrieve_labels(frame["llm_em"])
    train = adaptive_rag.sample_faithful(frame)
    if adaptive_rag.qids_sha256(train["qid"].tolist()) != adaptive_rag.FAITHFUL_QIDS_SHA256:
        raise SystemExit("the training sample differs from the 1,200 canonical questions")
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if args.smoke_n:
        n = args.smoke_n
        train, val, test = train.iloc[:n], val.iloc[:n].reset_index(drop=True), test.iloc[:n].reset_index(drop=True)
    return train, val, test


def run_setting(args: argparse.Namespace, epochs: int, train, val, test) -> dict:
    """Probabilities of one epoch setting (from disk when the run already finished)."""
    stem = args.out_dir / f"adaptive_rag_e{epochs}"
    meta_path = Path(f"{stem}.json")
    if meta_path.exists():
        return {
            **read_json(meta_path),
            "val_prob": np.load(f"{stem}_val_prob.npy"),
            "test_prob": np.load(f"{stem}_test_prob.npy"),
        }
    checkpoint = str(args.out_dir / f"ckpt_e{epochs}") if args.save_checkpoints else None
    run = adaptive_rag.run_epoch_setting(epochs, train, val, test, args.device, print, checkpoint)
    for part, frame in (("val", val), ("test", test)):
        np.save(f"{stem}_{part}_prob.npy", run[f"{part}_prob"])
        write_scores(f"{stem}_{part}.csv", frame["qid"], np.asarray(run[f"{part}_prob"], dtype=np.float64))
    meta = {
        "epochs": epochs,
        "steps": run["steps"],
        "seconds": run["seconds"],
        "device": args.device,
        "model": adaptive_rag.MODEL_NAME,
        "val_acc": adaptive_rag.validation_accuracy(run["val_prob"], val["adarag_label"].to_numpy()),
    }
    write_json(meta_path, meta)
    return {**meta, **run}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = load_data(args)
    runs = {epochs: run_setting(args, epochs, train, val, test) for epochs in args.epochs}
    best = adaptive_rag.select_epochs({e: r["val_acc"] for e, r in runs.items()})
    selected = runs[best]
    tau = decision_rule("adaptive_rag").select(selected["val_prob"], val["llm_f1"], val["rag_f1"])
    write_scores(args.out_dir / "adaptive_rag_selected_val.csv", val["qid"], np.asarray(selected["val_prob"], float))
    write_scores(args.out_dir / "adaptive_rag_selected_test.csv", test["qid"], np.asarray(selected["test_prob"], float))
    write_json(
        args.out_dir / "adaptive_rag_selection.json",
        {
            "selected_epochs": best,
            "tau": tau,
            "val_acc_by_epochs": {e: r["val_acc"] for e, r in runs.items()},
            "n_train": len(train),
        },
    )
    print(f"selected {best} epochs, tau {tau:.2f}")


if __name__ == "__main__":
    main()
