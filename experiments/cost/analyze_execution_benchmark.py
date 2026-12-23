"""Table 16, Figure 4 data and the execution text of Appendix G.5 and Sections 4.2 and 5: analyze the benchmark (CPU).

Scores the answers generated during execution against the frozen reference answers, summarizes each method on the
main repetition (plus the Self-RAG pass), computes the paired bootstrap of parallel BeneRAG minus every other method,
the latency ranges across repetitions and the latency ratios.

Inputs:  --runs run directory with <run>/e2e.jsonl for every repetition and the Self-RAG pass;
         --golds golds.jsonl written by freeze_benchmark_inputs.py
Outputs: --out summary.json, table16.md, figure_data.csv (one row per measured method; plotted by
         experiments/figures/execution_cost.py)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.cost import execution_analysis as ea
from benerag.io import read_jsonl, write_json, write_table
from benerag.paths import cost_dir

BENCHMARK = cost_dir("execution_benchmark")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=BENCHMARK / "runs")
    ap.add_argument("--golds", type=Path, default=BENCHMARK / "inputs" / "golds.jsonl")
    ap.add_argument("--main-rep", default="rep1")
    ap.add_argument("--reps", nargs="*", default=["rep1", "rep2", "rep3"])
    ap.add_argument("--selfrag", default="selfrag", help="Self-RAG run name ('none' to skip)")
    ap.add_argument("--out", type=Path, default=BENCHMARK / "analysis")
    return ap.parse_args()


def load_run(runs: Path, name: str, golds: dict) -> pd.DataFrame | None:
    """Scored records of one run, or None when the run does not exist."""
    path = runs / name / "e2e.jsonl"
    return ea.score_records(pd.DataFrame(read_jsonl(path)), golds) if path.exists() else None


def main() -> None:
    args = parse_args()
    golds = {r["qid"]: r["gold_answers"] for r in read_jsonl(args.golds)}
    main_run = load_run(args.runs, args.main_rep, golds)
    if main_run is None:
        raise SystemExit(f"no run {args.main_rep} under {args.runs}")
    selfrag = None if args.selfrag == "none" else load_run(args.runs, args.selfrag, golds)
    records = pd.concat([main_run, selfrag], ignore_index=True) if selfrag is not None else main_run
    methods = ea.summarize(records)
    repetitions = {}
    for name in args.reps:
        run = load_run(args.runs, name, golds)
        if run is not None:
            repetitions[name] = {m: {k: v[k] for k in ea.REPEAT_FIELDS} for m, v in ea.summarize(run).items()}
    paired = ea.paired_differences(records, list(methods))
    summary = {
        "main_run": args.main_rep,
        "pool": sorted(set(main_run["pool"])),
        "methods": methods,
        "paired_vs_benerag_par": paired,
        "repetitions": repetitions,
        "repetition_spread": ea.repetition_summary(repetitions),
        "ratios": ea.latency_ratios(methods),
    }
    write_json(args.out / "summary.json", summary)
    write_table(args.out / "figure_data.csv", ea.figure_data(methods))
    table = ea.table16_markdown(methods, paired)
    (args.out / "table16.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print("ratios:", summary["ratios"])


if __name__ == "__main__":
    main()
