"""Table 2 (transfer rows), Table H.3 and Appendix H.7: transfer of the frozen routers to unseen QA datasets.

BeneRAG (0.57), the unweighted F-B (0.21) and F-C (0.46) keep the thresholds of the source-validation U_call rule.
TriviaQA is reported on the questions outside the 2,000-question development subset; BeneRAG minus Always RAG is also
given on that subset and on all TriviaQA questions.

Inputs:  dataset frames (build_suite_frames.py), dataset scores (score_dataset_transfer.py), seed-42 source
         validation scores of benerag / fb / fc, the canonical frame and split, the TriviaQA development qids
Outputs: <out-dir>/dataset_transfer.json (unrounded) and dataset_transfer.md

Example:
    python experiments/transfer/dataset_transfer.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.analysis.reporting import write_report
from benerag.io import read_table
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    data_path,
    development_qids_path,
    run_stem,
    score_file,
    transfer_dir,
)
from benerag.policy import source_threshold
from benerag.transfer.datasets import (
    CONTROLS,
    DATASET_LABELS,
    DATASETS,
    EXCLUSION_CHECK,
    FROZEN_CONTROL,
    PRIMARY,
    REPORTED_SUBSET,
    ROUTER_COLUMNS,
    budget_counts,
    evaluate_dataset,
    table_rows,
)
from benerag.transfer.report import num, signed, table, with_ci
from benerag.transfer.scoring import read_score_column


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(canonical_split_path()))
    ap.add_argument("--frame", default=str(canonical_frame_path()), help="source router frame (threshold rule)")
    ap.add_argument(
        "--datasets-dir",
        default=str(data_path("transfer", "suite")),
        help="holds <dataset>/frame.parquet (experiments/data/build_suite_frames.py)",
    )
    ap.add_argument("--scores-dir", default=str(transfer_dir("dataset_scores")))
    ap.add_argument(
        "--development-qids",
        default=str(development_qids_path()),
        help="table with a qid column: the 2,000-question TriviaQA development subset",
    )
    for router in ROUTER_COLUMNS.values():
        ap.add_argument(f"--{router}-val", default=str(score_file(run_stem(router), "val")))
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    return ap.parse_args()


def report(results: dict, taus: dict) -> list[str]:
    """Markdown tables of the printed quantities."""
    lines = [
        "# Dataset transfer of the frozen routers",
        "",
        "Thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in taus.items()),
        "",
        "## Table 2 transfer rows",
        "",
    ]
    lines += table(
        ["Dataset", "n", "Always LLM", "Always RAG", "BeneRAG", "RR"],
        [
            [r["dataset"], str(r["n"]), num(r["Always LLM"]), num(r["Always RAG"]), num(r["BeneRAG"]), num(r["RR"])]
            for r in table_rows(results)
        ],
    )
    lines += ["", "## BeneRAG vs fixed policies (Table H.3, Appendix H.7)", ""]
    rows = []
    for d in DATASETS:
        b = results[d][REPORTED_SUBSET[d]][PRIMARY]
        rows.append(
            [
                DATASET_LABELS[d],
                with_ci(b["vs_LLM"]["mean"], b["vs_LLM"]["ci95"]),
                with_ci(b["vs_RAG"]["mean"], b["vs_RAG"]["ci95"]),
                num(b["AUROC_benefit"]),
                signed(b["dU_vs_LLM"]),
            ]
        )
    lines += table(["Dataset", "minus Always LLM", "minus Always RAG", "benefit AUROC", "dU_call vs Always LLM"], rows)
    lines += [
        "",
        "TriviaQA BeneRAG minus Always RAG: "
        + ", ".join(
            f"{sub} ({results['triviaqa'][sub]['n']}) {with_ci(c['mean'], c['ci95'])}"
            for sub in EXCLUSION_CHECK
            for c in [results["triviaqa"][sub]["vs_RAG"]]
        ),
    ]
    key = f"{PRIMARY} minus {FROZEN_CONTROL}"
    lines += ["", "## F-B and F-C controls (Appendix H.7)", "", "At the source thresholds:", ""]
    lines += table(
        ["Dataset", "BeneRAG F1", "F-C F1", "F-C RR", key],
        [
            [
                DATASET_LABELS[d],
                num(r[PRIMARY]["F1"]),
                num(r[FROZEN_CONTROL]["F1"]),
                num(r[FROZEN_CONTROL]["RR"]),
                with_ci(r[key]["mean"], r[key]["ci95"]),
            ]
            for d in DATASETS
            for r in [results[d][REPORTED_SUBSET[d]]]
        ],
    )
    lines += ["", "At exact budgets:", ""]
    rows = [
        [DATASET_LABELS[d], other, *(with_ci(c[b]["mean"], c[b]["ci95"]) for b in ("30%", "50%", "70%"))]
        for d in DATASETS
        for other in CONTROLS
        for c in [results[d][REPORTED_SUBSET[d]][f"budget {PRIMARY} minus {other}"]]
    ]
    lines += table(["Dataset", "Control", "30%", "50%", "70%"], rows)
    for other in CONTROLS:
        c = budget_counts(results, other)
        lines.append(
            f"\nBeneRAG ahead of {other}: {c['point_above_zero']} of {c['of']} pairs "
            f"({c['ci_above_zero']} with CI above zero, {c['ci_below_zero']} below)."
        )
    return lines


def main() -> None:
    args = parse_args()
    taus = {
        name: source_threshold(args.frame, args.split, getattr(args, f"{col}_val"))
        for name, col in ROUTER_COLUMNS.items()
    }
    development = set(read_table(args.development_qids, columns=["qid"])["qid"])
    results = {}
    for dataset in DATASETS:
        frame = read_table(Path(args.datasets_dir) / dataset / "frame.parquet", columns=["qid", "llm_f1", "rag_f1"])
        path = Path(args.scores_dir) / f"{dataset}.csv"
        scores = {name: read_score_column(path, col, frame["qid"]) for name, col in ROUTER_COLUMNS.items()}
        results[dataset] = evaluate_dataset(dataset, frame, scores, taus, development)
    path = write_report(
        args.out_dir,
        "dataset_transfer",
        {"taus": taus, "datasets": results, "table_rows": table_rows(results)},
        report(results, taus),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
