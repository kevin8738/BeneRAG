"""Table 16 (Appendix G.5): fix the execution-benchmark inputs before any measurement (CPU).

Questions, reference answers and operating points are fixed before measurement. Only validation outcomes are read
(for the thresholds). With --check-rows N, N validation texts are re-scored on CPU with each router checkpoint and
must reproduce the stored validation scores to 1e-5.

Inputs:  --branches merged branch outputs (qid, question, gold_answers); --split canonical split; --frame canonical
         router frame; --corpus shared-corpus directory; BeneRAG / Q-B checkpoints and validation scores;
         Adaptive-RAG / SKR checkpoints and thresholds
Outputs: --out questions.jsonl (pool, role, index, qid, question; no reference answers), golds.jsonl (read only by
         analyze_execution_benchmark.py), operating_points.json (BeneRAG and Q-B thresholds of Appendix C.2),
         methods_config.json (Adaptive-RAG / SKR checkpoints and thresholds, SeaKR delta and hidden layer),
         protocol.json (``benerag.cost.protocol.PROTOCOL``)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.baselines.seakr import UNCERTAINTY_DELTA
from benerag.cost import protocol
from benerag.cost.question_routers import TextRouter
from benerag.data.shared_corpus import RETRIEVAL_FILE
from benerag.io import read_scores, read_table, sha256_file, write_json, write_jsonl
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    cost_dir,
    merged_branch_outputs_path,
    shared_corpus_dir,
)
from benerag.router.serialize import restrict_texts
from benerag.text import parse_gold_answers

CHECK_SEED = 7
CHECK_TOL = 1e-5
ROUTER_INPUTS = {"benerag": "full", "qb": "question"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--branches",
        type=Path,
        default=merged_branch_outputs_path(),
        help="question source (qid, question, gold_answers); its row order defines the selection",
    )
    ap.add_argument("--split", type=Path, default=canonical_split_path())
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--corpus", type=Path, default=shared_corpus_dir())
    ap.add_argument("--benerag-checkpoint", type=Path, required=True)
    ap.add_argument("--benerag-val-scores", type=Path, required=True)
    ap.add_argument("--qb-checkpoint", type=Path, required=True)
    ap.add_argument("--qb-val-scores", type=Path, required=True)
    ap.add_argument("--adaptive-rag-checkpoint", type=Path, required=True, help="save_pretrained T5 directory")
    ap.add_argument("--adaptive-rag-tau", type=float, required=True)
    ap.add_argument("--skr-checkpoint", type=Path, required=True)
    ap.add_argument("--skr-tau", type=float, required=True)
    ap.add_argument("--check-rows", type=int, default=64)
    ap.add_argument("--out", type=Path, default=cost_dir("execution_benchmark", "inputs"))
    return ap.parse_args()


def question_pools(args: argparse.Namespace) -> list[tuple[str, str, pd.DataFrame]]:
    """(pool, role, rows) for the measured and warm-up questions of the test and validation pools."""
    source = read_table(args.branches, columns=["qid", "question", "gold_answers"], keep_default_na=False)
    split = read_table(args.split, columns=["qid", "split"])
    frame = read_table(args.frame, columns=["qid", "split"])
    shared = read_table(args.corpus / RETRIEVAL_FILE, columns=["qid", "split"])
    in_split = {name: set(part["qid"]) for name, part in split.groupby("split")}
    in_frame = {name: set(part["qid"]) for name, part in frame.groupby("split")}
    in_shared = {name: set(part["qid"]) for name, part in shared.groupby("split")}
    test, test_warm = protocol.select_test_questions(source, in_split["test"], in_shared["test"])
    val, val_warm = protocol.select_validation_questions(source, in_frame["val"], in_shared["val"])
    return [
        ("test", "measured", test),
        ("test", "warmup", test_warm),
        ("val", "measured", val),
        ("val", "warmup", val_warm),
    ]


def write_questions(pools: list[tuple[str, str, pd.DataFrame]], out: Path) -> None:
    questions, golds = [], []
    for pool, role, rows in pools:
        records = zip(rows["qid"], rows["question"], rows["gold_answers"], strict=True)
        for i, (qid, question, gold) in enumerate(records):
            questions.append({"pool": pool, "role": role, "index": i, "qid": str(qid), "question": str(question)})
            golds.append(
                {
                    "qid": str(qid),
                    "pool": pool,
                    "gold_answers": [str(g) for g in parse_gold_answers(gold)],
                }
            )
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "golds.jsonl", golds)


def router_check(checkpoint: Path, texts: list[str], stored: np.ndarray) -> dict:
    """Re-score validation texts on CPU and compare with the stored validation scores."""
    router = TextRouter(checkpoint, "cpu", tau=0.0)
    diff = np.abs(np.array([router.score(t) for t in texts]) - stored)
    return {
        "rows": len(texts),
        "max_abs_diff": float(diff.max()),
        "tol": CHECK_TOL,
        "pass": bool(diff.max() <= CHECK_TOL),
    }


def operating_points(args: argparse.Namespace) -> dict:
    """Paper-rule thresholds of the BeneRAG and Q-B routers on the canonical validation split."""
    val = read_table(args.frame, columns=["qid", "split", "text", "llm_f1", "rag_f1"])
    val = val[val["split"].eq("val")].reset_index(drop=True)
    picks = (
        np.random.default_rng(CHECK_SEED).choice(len(val), args.check_rows, replace=False) if args.check_rows else []
    )
    points = {}
    for name, checkpoint, scores_path in (
        ("benerag", args.benerag_checkpoint, args.benerag_val_scores),
        ("qb", args.qb_checkpoint, args.qb_val_scores),
    ):
        scores = read_scores(scores_path, val["qid"])
        point: dict[str, float | str | dict] = {
            **protocol.paper_threshold(scores, val["llm_f1"].to_numpy(float), val["rag_f1"].to_numpy(float)),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "val_scores": str(scores_path),
            "val_scores_sha256": sha256_file(scores_path),
            "router_input": ROUTER_INPUTS[name],
        }
        if len(picks):
            texts = restrict_texts(val["text"].to_numpy()[picks].tolist(), ROUTER_INPUTS[name])
            point["cpu_check"] = router_check(checkpoint, texts, scores[picks])
        points[name] = point
    return points


def methods_config(args: argparse.Namespace) -> dict:
    return {
        "adaptive_rag": {
            "checkpoint": str(args.adaptive_rag_checkpoint),
            "tau": args.adaptive_rag_tau,
            "checkpoint_sha256": protocol.checkpoint_sha256(args.adaptive_rag_checkpoint),
        },
        "skr": {
            "checkpoint": str(args.skr_checkpoint),
            "tau": args.skr_tau,
            "checkpoint_sha256": protocol.checkpoint_sha256(args.skr_checkpoint),
        },
        # SeaKR: fixed delta = -6 at the middle hidden state (text layers // 2, chosen when the model is loaded).
        "seakr": {"delta": UNCERTAINTY_DELTA, "layer_index": None},
    }


def main() -> None:
    args = parse_args()
    write_questions(question_pools(args), args.out)
    points = operating_points(args)
    write_json(args.out / "operating_points.json", points)
    write_json(args.out / "methods_config.json", methods_config(args))
    write_json(args.out / "protocol.json", protocol.PROTOCOL)
    for name, point in points.items():
        print(f"{name}: tau {point['tau']} {point.get('cpu_check', '')}")


if __name__ == "__main__":
    main()
