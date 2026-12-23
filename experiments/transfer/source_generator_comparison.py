"""Appendix H.9 / Table H.6: seed-42 source-domain results of Qwen2.5-7B-Instruct and Qwen3.5-9B as source generators.

Each source generator is evaluated on its own router frame over the same 10,000 canonical test questions: Always
LLM, Always RAG and the seed-42 Q-B, F-C and unweighted F-B routers trained on that generator's observations
(BeneRAG as well for Qwen3.5-9B). Benefit AUROC and F1 at the exact 30/50/70% budgets follow Table 8; F1, RR and
U_call (Eq. (7)) are taken at the validation-U_call threshold of Appendix C.2 (retrieve iff score > tau, Eq. (6)).

Inputs:  --qwen25-frame: Qwen2.5-7B-Instruct router frame (build_frame.py on its merged branch outputs)
         --frame: canonical Qwen3.5-9B router frame
         router scores <estimator>_qwen25_s42_{val,test}.csv and <estimator>_s42_{val,test}.csv (--scores-dir, --score-map)
Outputs: <out-dir>/source_generator_comparison.json (unrounded) and source_generator_comparison.md

Upstream of the Qwen2.5-7B-Instruct rows (the Qwen3.5-9B rows come from the canonical pipeline):
    python experiments/generation/generate_branches.py --generator qwen25_7b --job llm   (then --job conf, --job rag)
    python experiments/data/merge_branch_outputs.py --generator qwen25_7b
    python experiments/router/build_frame.py --merged data/branches/merged_branch_outputs_qwen25_7b.csv \
        --out data/frames/router_frame_qwen25_7b.parquet
    python experiments/router/train_router.py --frame data/frames/router_frame_qwen25_7b.parquet --tag qwen25 \
        --estimator qb   (likewise --estimator fc and --estimator fb; seed 42)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.io import ScoreRegistry
from benerag.metrics import benefit_auroc, fixed_policy_metrics, policy_metrics
from benerag.paths import qwen25_frame_path, run_stem, transfer_dir
from benerag.policy import BUDGETS, budget_label, exact_budget_f1, invoke, select_threshold
from benerag.router import REFERENCE_SEED
from benerag.router.frame import load_split
from benerag.transfer.report import half_up, num, table


@dataclass(frozen=True)
class SourceGenerator:
    """A source generator of Table H.6: display label, run-stem tag of its routers and the routers it reports."""

    label: str
    tag: str
    estimators: tuple[str, ...]


QWEN25 = SourceGenerator("Qwen2.5-7B-Instruct", "qwen25", ("qb", "fc", "fb"))
QWEN35 = SourceGenerator("Qwen3.5-9B", "", ("qb", "fc", "fb", "benerag"))
ESTIMATOR_LABELS = {"qb": "Q-B", "fc": "F-C", "fb": "F-B (unweighted)", "benerag": "BeneRAG"}
FIXED_ROWS = ("Always LLM", "Always RAG")
BUDGET_COLUMNS = tuple(f"F1@{budget_label(b)}" for b in BUDGETS)
OPERATING_POINT = ("F1", "RR", "U_call")
COLUMNS = ("benefit_AUROC", *BUDGET_COLUMNS, *OPERATING_POINT)
HEADER = ("Generator / policy", "Ben. AUROC", "F1, 30%", "F1, 50%", "F1, 70%", "F1", "RR", "U_call")


def branch_f1(split: pd.DataFrame) -> dict[str, np.ndarray]:
    """No-retrieval and retrieval F1 of the rows of one split."""
    return {"llm_f1": split["llm_f1"].to_numpy(float), "rag_f1": split["rag_f1"].to_numpy(float)}


def router_row(registry: ScoreRegistry, stem: str, val: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    """One router: benefit AUROC and F1 at the exact budgets (Table 8), and F1, RR and U_call at the threshold that
    maximizes validation U_call (Appendix C.2; retrieve iff score > tau, Eq. (6))."""
    val_scores = registry.scores(stem, "val", val["qid"])
    test_scores = registry.scores(stem, "test", test["qid"])
    tau = select_threshold(val_scores, val["llm_f1"], val["rag_f1"])
    outcomes = branch_f1(test)
    budgets = exact_budget_f1(test_scores, outcomes["llm_f1"], outcomes["rag_f1"])
    point = policy_metrics(invoke(test_scores, tau), outcomes)
    return {
        "tau": tau,
        "benefit_AUROC": benefit_auroc(test["y_benefit"], test_scores),
        **{column: budgets[b] for column, b in zip(BUDGET_COLUMNS, BUDGETS, strict=True)},
        **{key: point[key] for key in OPERATING_POINT},
    }


def generator_rows(
    registry: ScoreRegistry, frame_path: str | Path, generator: SourceGenerator, seed: int = REFERENCE_SEED
) -> dict[str, object]:
    """The Table H.6 block of one source generator on its own router frame."""
    val, test = (load_split(frame_path, split) for split in ("val", "test"))
    fixed = fixed_policy_metrics(branch_f1(test))
    rows: dict[str, dict] = {label: {key: fixed[label][key] for key in OPERATING_POINT} for label in FIXED_ROWS}
    rows.update(
        {
            ESTIMATOR_LABELS[e]: router_row(registry, run_stem(e, seed, generator.tag), val, test)
            for e in generator.estimators
        }
    )
    return {"frame": str(frame_path), "tag": generator.tag, "n_val": len(val), "n_test": len(test), "rows": rows}


def cell(row: dict, column: str) -> str:
    """Printed cell: RR to three decimals (half-up), other values to four; '-' where a policy has no score."""
    if column not in row:
        return "-"
    return half_up(row[column]) if column == "RR" else num(row[column])


def report_lines(blocks: dict[str, dict]) -> list[str]:
    """Table H.6 as Markdown lines (one block per source generator)."""
    rows = []
    for label, block in blocks.items():
        rows.append([f"*{label}*", *([""] * len(COLUMNS))])
        rows += [[name, *(cell(row, c) for c in COLUMNS)] for name, row in block["rows"].items()]
    return table(list(HEADER), rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--qwen25-frame", default=str(qwen25_frame_path()), help="Qwen2.5-7B-Instruct router frame")
    ap.add_argument("--out-dir", default=str(transfer_dir("results")))
    args = ap.parse_args()
    registry = registry_from_args(args)
    blocks = {
        QWEN25.label: generator_rows(registry, args.qwen25_frame, QWEN25),
        QWEN35.label: generator_rows(registry, args.frame, QWEN35),
    }
    path = write_result(
        args.out_dir,
        "source_generator_comparison",
        {"seed": REFERENCE_SEED, "generators": blocks},
        "Seed-42 source-domain results of the two source generators (Table H.6)",
        report_lines(blocks),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
