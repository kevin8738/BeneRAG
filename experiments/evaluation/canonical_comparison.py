"""Tables D.1-D.2, Figure 3 data and the Appendix D.3 gains: canonical comparison with the adaptive references.

BeneRAG (seed 42 at its validation tau) is compared with Always LLM / Always RAG and the stored outputs of Self-RAG,
SeaKR, Rowen, Adaptive-RAG, SKR and the information-need routers on the canonical test split (Section 4.3): pooled
F1 / RR / U_call and thresholds (Table D.1), per-dataset rows with question-bootstrap CIs (Table D.2, Figure 3), and
the paired bootstrap CIs of the F1 gains of Appendix D.3. Baselines whose outputs are missing are skipped.

Reads:  the router frame, the BeneRAG score files, the merged branch outputs (Self-RAG gold aliases) and the
        ``experiments/baselines`` outputs (--self-rag, --seakr, --rowen, --adaptive-rag, --skr, --info-need).
Writes: <out-dir>/canonical_comparison.{json,md} and <out-dir>/main_results_data.json (input of Figure 3).

Example:
    python experiments/evaluation/canonical_comparison.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.analysis.canonical_comparison import comparison_report, figure_data
from benerag.analysis.reporting import markdown_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.baselines.canonical import (
    BaselineInputs,
    evaluate_baselines,
    fixed_policies,
    reference_policy,
    stem_exists,
)
from benerag.io import expand_paths, write_json
from benerag.paths import baselines_dir, evaluation_dir, merged_branch_outputs_path, run_stem
from benerag.router.frame import DATASET_LABELS, load_split


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--merged", type=Path, default=merged_branch_outputs_path(), help="gold aliases for Self-RAG")
    ap.add_argument("--self-rag", nargs="*", default=[str(baselines_dir("selfrag", "selfrag_shard*.jsonl"))])
    ap.add_argument("--seakr", nargs="*", default=[str(baselines_dir("seakr", "seakr_probes_test.jsonl"))])
    ap.add_argument("--rowen", nargs="*", default=[str(baselines_dir("rowen", "rowen_shard*.jsonl"))])
    ap.add_argument("--adaptive-rag", type=Path, default=baselines_dir("adaptive_rag", "adaptive_rag_selected"),
                    help="score stem <stem>_val.csv / <stem>_test.csv")
    ap.add_argument("--skr", type=Path, default=baselines_dir("skr", "skr"), help="score stem")
    ap.add_argument("--info-need", type=Path, default=baselines_dir("info_need"),
                    help="directory with gen_val.jsonl and gen_test.jsonl")
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    return ap.parse_args()


def report_lines(report: dict) -> list[str]:
    """Markdown tables of Table D.1, Table D.2 and the gains paragraph."""
    lines = ["## Pooled (Table D.1)", ""]
    lines += markdown_table(["Method", "F1", "RR", "U_call", "tau"],
                            [[m, r["f1"], r["rr"], r["u"], report["thresholds"].get(m)]
                             for m, r in report["pooled"].items()])
    for ds, rows in report["per_dataset"].items():
        lines += ["", f"## {DATASET_LABELS[ds]} (Table D.2, Figure 3)", ""]
        lines += markdown_table(["Method", "F1", "F1 95% CI", "RR", "U_call", "U_call 95% CI"],
                                [[m, r["f1"], r["f1_ci"], r["rr"], r["u"], r["u_ci"]] for m, r in rows.items()])
    for scope, rows in report["gains"].items():
        lines += ["", f"## BeneRAG F1 gains ({scope})", ""]
        lines += markdown_table(["Difference", "mean", "95% CI"], [[k, v["mean"], v["ci95"]] for k, v in rows.items()],
                                signed=True)
    return lines


def main() -> None:
    args = parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    inputs = BaselineInputs(seakr=expand_paths(args.seakr), rowen=expand_paths(args.rowen),
                            adaptive_rag=args.adaptive_rag if stem_exists(args.adaptive_rag) else None,
                            skr=args.skr if stem_exists(args.skr) else None,
                            self_rag=expand_paths(args.self_rag), merged_outputs=args.merged,
                            info_need=args.info_need if (args.info_need / "gen_test.jsonl").exists() else None)
    results = {**fixed_policies(test), **evaluate_baselines(inputs, val, test)}
    mismatch = [name for name, r in results.items() if r.extra.get("stored_decisions_match") is False]
    if mismatch:
        raise SystemExit(f"decisions of {mismatch} differ from their stored decisions")
    registry, stem = registry_from_args(args), run_stem("benerag")
    benerag = reference_policy("benerag", registry.scores(stem, "val", val["qid"]),
                               registry.scores(stem, "test", test["qid"]), val, test)
    report = comparison_report(results, benerag, test["dataset"].to_numpy())
    write_json(Path(args.out_dir) / "main_results_data.json", figure_data(report))
    write_result(args.out_dir, "canonical_comparison", report, "Canonical comparison",
                 report_lines(report))


if __name__ == "__main__":
    main()
