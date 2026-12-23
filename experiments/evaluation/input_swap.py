"""Appendix F.2 (question-conditioned observation controls): input swaps and question-score-matched deciles.

  score    rescore the canonical test texts with the frozen seed-42 BeneRAG checkpoint: original, answer block swapped
           with a same-dataset partner, question swapped (CPU or GPU); the original rescoring is gated against the
           stored test scores
  analyze  benefit AUROC of the three inputs, the answer-block decrement (a) - (b), and the within-decile AUROC of
           BeneRAG and of the question-only Q-B score, with question-bootstrap CIs

Questions are taken in canonical split-file order.

Reads:  score: the canonical split, the router frame, the checkpoint (--checkpoint) and the stored test scores of
        benerag_s42; analyze: the router frame, the swap scores and the test scores of benerag_s42 and qb_s42.
Writes: score: <out-dir>/input_swap/swap_scores_benerag.csv; analyze: <out-dir>/input_swap.{json,md}.

Examples:
    python experiments/evaluation/input_swap.py score --checkpoint outputs/router/checkpoints/benerag_s42.pt
    python experiments/evaluation/input_swap.py analyze
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.analysis.input_swap import (
    input_swap_analysis,
    split_observations,
    swapped_texts,
    within_dataset_derangement,
)
from benerag.analysis.reporting import markdown_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.labels import benefit_label
from benerag.paths import canonical_split_path, evaluation_dir, run_stem
from benerag.router.frame import read_split

ESTIMATOR = "benerag"
ROWS = (
    ("original", "(a) original"),
    ("answer_swapped", "(b) answer block swapped"),
    ("question_swapped", "(c) question swapped"),
    ("original_minus_answer_swapped", "(a) - (b)"),
    ("within_decile_router", "within Q-B deciles: BeneRAG"),
    ("within_decile_question_only", "within Q-B deciles: Q-B"),
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["score", "analyze"])
    add_input_arguments(ap)
    ap.add_argument("--split-file", default=str(canonical_split_path()), help="canonical split (question order)")
    ap.add_argument("--checkpoint", help="checkpoint of the seed-42 BeneRAG router (score)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gate-tol", type=float, default=1e-5)
    ap.add_argument("--swap-dir", default=None, help="default <out-dir>/input_swap")
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    args.swap_dir = Path(args.swap_dir or Path(args.out_dir) / "input_swap")
    return args


def test_rows(args: argparse.Namespace) -> pd.DataFrame:
    """Canonical test rows (text, dataset, outcomes) in split-file order."""
    order = [q for q, s in read_split(args.split_file).items() if s == "test"]
    frame = pd.read_parquet(
        args.frame, columns=["qid", "split", "dataset", "text", "llm_f1", "rag_f1"], filters=[("split", "==", "test")]
    )
    frame["qid"] = frame["qid"].astype(str)
    rows = frame.set_index("qid").reindex(order)
    if rows["text"].isna().any():
        raise SystemExit("the frame does not cover the canonical test questions")
    return rows.reset_index()


def score(args: argparse.Namespace) -> None:
    from benerag.router.score import score_checkpoint

    rows = test_rows(args)
    texts = rows["text"].tolist()
    partner, ok = within_dataset_derangement(rows["dataset"].to_numpy())
    if not (ok and split_observations(texts)[2]):
        raise SystemExit("text split or derangement check failed")
    answer_swapped, question_swapped = swapped_texts(texts, partner)
    stored = registry_from_args(args).scores(run_stem(ESTIMATOR), "test", rows["qid"])
    original = score_checkpoint(args.checkpoint, texts, args.device)
    gap = float(np.abs(original - stored).max())
    if gap > args.gate_tol:
        raise SystemExit(f"rescored original differs from the stored scores by {gap:.3g}")
    table = pd.DataFrame(
        {
            "qid": rows["qid"],
            "partner_qid": rows["qid"].to_numpy()[partner],
            "dataset": rows["dataset"],
            "stored": stored,
            "score_a": original,
            "score_b": score_checkpoint(args.checkpoint, answer_swapped, args.device),
            "score_c": score_checkpoint(args.checkpoint, question_swapped, args.device),
        }
    )
    args.swap_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.swap_dir / f"swap_scores_{ESTIMATOR}.csv", index=False)


def analyze(args: argparse.Namespace) -> None:
    rows = test_rows(args)
    labels = benefit_label(rows["llm_f1"], rows["rag_f1"])
    registry = registry_from_args(args)
    question_only = registry.scores(run_stem("qb"), "test", rows["qid"])
    swap = pd.read_csv(args.swap_dir / f"swap_scores_{ESTIMATOR}.csv", dtype={"qid": str, "partner_qid": str})
    if swap["qid"].tolist() != rows["qid"].tolist():
        raise SystemExit(f"swap scores of {ESTIMATOR} are not in canonical test order")
    swaps = {
        "original": swap["score_a"].to_numpy(float),
        "answer_swapped": swap["score_b"].to_numpy(float),
        "question_swapped": swap["score_c"].to_numpy(float),
    }
    stored = registry.scores(run_stem(ESTIMATOR), "test", rows["qid"])
    estimates = input_swap_analysis(labels, stored, question_only, swaps)
    result = {
        "n": len(rows),
        "router": run_stem(ESTIMATOR),
        **estimates,
    }
    lines = markdown_table(
        ["Quantity", "point [95% CI]"],
        [
            [label, f"{estimates[key]['point']:.4f} [{estimates[key]['ci95'][0]:.4f}, {estimates[key]['ci95'][1]:.4f}]"]
            for key, label in ROWS
        ],
    )
    write_result(args.out_dir, "input_swap", result, "Question-conditioned input swaps", lines)


MODES = {"score": score, "analyze": analyze}


def main() -> None:
    args = parse_args()
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
