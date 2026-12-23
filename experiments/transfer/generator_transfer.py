"""Tables 4 and 17, Tables H.1 and H.2, Appendix H.1 and H.6 texts: zero-shot generator transfer of frozen BeneRAG.

On the source and the six targets: the frozen operating point at the source threshold (0.57). On the six targets:
BeneRAG minus the common F-C router at exact 30/50/70% budgets and minus Q-B at 50%, threshold recalibration
(frozen / U_call / F1 preservation) on 50 random 2,000-question calibration splits, and the oracle headroom.

Inputs:  target frames (build_target_frames.py), target scores (score_targets.py: benerag, fc), seed-42 source
         router scores (benerag val/test, qb test) and the canonical frame and split (source threshold)
Outputs: <out-dir>/generator_transfer.json (unrounded) and generator_transfer.md

Example:
    python experiments/transfer/generator_transfer.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benerag.analysis.reporting import write_report
from benerag.io import read_scores, read_table
from benerag.paths import canonical_frame_path, canonical_split_path, run_stem, score_file, transfer_dir
from benerag.policy import source_threshold
from benerag.transfer.report import half_up, num, signed, table, with_ci
from benerag.transfer.scoring import TARGET_ROUTERS, read_score_column
from benerag.transfer.study import Instance, TransferStudy, comparison_key, generator_transfer_study
from benerag.transfer.targets import LABELS, SOURCE, TARGETS, canonical_qids

RULES = ("frozen", "U_call", "F1 preservation")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frame", default=str(canonical_frame_path()), help="source router frame (threshold rule)")
    ap.add_argument("--frames-dir", default=str(transfer_dir("targets")))
    ap.add_argument("--scores-dir", default=str(transfer_dir("scores")))
    ap.add_argument("--benerag-test", default=str(score_file(run_stem("benerag"), "test")))
    ap.add_argument(
        "--qb-test",
        default=str(score_file(run_stem("qb"), "test")),
        help="question-only Q-B source test scores (apply to every target unchanged)",
    )
    ap.add_argument("--benerag-val", default=str(score_file(run_stem("benerag"), "val")))
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    return ap.parse_args()


def outcomes(frames_dir: str | Path, name: str, qids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """No-retrieval and retrieval F1 of one generator, in the order of ``qids``."""
    frame = read_table(Path(frames_dir) / f"{name}_test.parquet").set_index("qid").reindex(qids)
    return frame["llm_f1"].to_numpy(float), frame["rag_f1"].to_numpy(float)


def load_instances(args: argparse.Namespace, qids: list[str]) -> tuple[Instance, list[Instance]]:
    """The source with its BeneRAG test scores and every target with its BeneRAG, F-C and Q-B scores."""
    source = Instance(
        SOURCE, *outcomes(args.frames_dir, SOURCE, qids), {"benerag": read_scores(args.benerag_test, qids)}
    )
    question_only = read_scores(args.qb_test, qids)
    targets = []
    for name in TARGETS:
        path = Path(args.scores_dir) / f"{name}_test.csv"
        scores = {router: read_score_column(path, router, qids) for router in TARGET_ROUTERS}
        targets.append(Instance(name, *outcomes(args.frames_dir, name, qids), {**scores, "qb": question_only}))
    return source, targets


def report(res: TransferStudy) -> list[str]:
    """Markdown summary of the printed quantities."""
    names, targets = res["instances"], res["instances"][1:]
    lines = [
        f"# Zero-shot generator transfer (BeneRAG, tau {res['tau']:.2f})",
        "",
        "## Frozen operating point (Tables 4 and 17)",
        "",
    ]
    lines += table(
        [
            "Generator",
            "Always LLM",
            "Always RAG",
            "BeneRAG F1",
            "RR",
            "Benefit AUROC",
            "dF1 vs Always RAG",
            "dU_call vs Always RAG",
        ],
        [
            [
                LABELS[n],
                num(f["always_llm_F1"]),
                num(f["always_rag_F1"]),
                num(f["F1"]),
                half_up(f["RR"]),
                num(f["benefit_AUROC"]),
                with_ci(f["dF1"], f["dF1_CI"]),
                with_ci(f["dU"], f["dU_CI"]),
            ]
            for n in names
            for f in [res["frozen"][n]]
        ],
    )
    fc, qb = comparison_key("fc"), comparison_key("qb")
    lines += ["", "## Exact budgets: BeneRAG minus F-C (Table H.1) and minus Q-B at 50% (Appendix H.6)", ""]
    lines += table(
        ["Generator", "30%", "50%", "70%", "vs Q-B 50%"],
        [
            [
                LABELS[n],
                *(with_ci(c[b]["mean"], c[b]["ci95"]) for b in ("30%", "50%", "70%")),
                with_ci(q["50%"]["mean"], q["50%"]["ci95"]),
            ]
            for n in targets
            for c, q in [(res["budgets"][n][fc], res["budgets"][n][qb])]
        ],
    )
    count_fc, count_qb = res["budget_counts"][fc], res["budget_counts"][qb]
    lines += [
        "",
        f"BeneRAG minus F-C: CI above zero in {count_fc['ci_above_zero']} of {count_fc['of']} target-budget "
        f"cells, below zero in {count_fc['ci_below_zero']}.",
        f"BeneRAG minus Q-B at 50%: point estimate above zero on {count_qb['point_above_zero']} of "
        f"{count_qb['of']} targets, CI above zero on {count_qb['ci_above_zero']}.",
        "",
        "## Threshold adaptation on 2,000 target labels, 50 splits (Table H.2)",
        "",
    ]
    lines += table(
        ["Generator", *(f"{rule} dF1 (RR)" for rule in RULES), "oracle headroom"],
        [
            [
                LABELS[n],
                *(
                    f"{signed(res['recalibration'][n][rule]['dF1_mean'])} "
                    f"({num(res['recalibration'][n][rule]['RR_mean'], 3)})"
                    for rule in RULES
                ),
                num(res["headroom"][n]),
            ]
            for n in targets
        ],
    )
    return lines


def main() -> None:
    args = parse_args()
    qids = canonical_qids(args.split, "test")
    tau = source_threshold(args.frame, args.split, args.benerag_val)
    res = generator_transfer_study(*load_instances(args, qids), tau)
    path = write_report(args.out_dir, "generator_transfer", res, report(res))
    print(f"tau {tau:.2f}; wrote {path}")


if __name__ == "__main__":
    main()
