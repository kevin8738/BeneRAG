"""Table G.1, Appendix G.4 and the Section 4.4 five-seed sentence: five-seed retraining on the shared corpus (CPU).

Reports exact-budget F1 (mean, SD, seed-paired t-test, wins), BeneRAG - F-B at each budget with the pooled
question-bootstrap CI, and the own-threshold comparisons of BeneRAG with Always RAG and F-C.

Inputs:  --frame protocols/shared_corpus/frame.parquet; --scores-dir score files of BeneRAG, unweighted F-B and F-C
         retrained on it with seeds 42-46 (``train_router.py --frame <frame> --tag shared_corpus --seed <s>``)
Outputs: --out-dir shared_corpus_seeds.json, shared_corpus_seeds.md

Example:
  python experiments/protocols/shared_corpus_seeds.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.io import ScoreSource, read_table, write_json
from benerag.paths import protocol_frame_path, protocol_results_dir, run_stem, scores_dir
from benerag.protocols.adaptation import ESTIMATORS
from benerag.protocols.evaluation import SplitOutcomes
from benerag.protocols.report import num, table
from benerag.protocols.seeds import (
    BUDGET_LABELS,
    SEEDS,
    budget_aggregate,
    budget_seed_summary,
    budget_served_by_seed,
    own_threshold_aggregate,
    own_threshold_policies,
    own_threshold_seed_cis,
)
from benerag.router.frame import split_frame

TABLE_G1 = ("BeneRAG", "F-B", "F-C")
OWN_THRESHOLD = ("BeneRAG", "F-C")
PROTOCOL = "shared_corpus"


def markdown(result: dict) -> list[str]:
    agg = result["budget_aggregate"]
    rows = [
        [name] + [f"{num(agg[f'{name} {b}']['mean'])} ± {num(agg[f'{name} {b}']['sd'])}" for b in BUDGET_LABELS]
        for name in TABLE_G1
    ]
    for name in ("BeneRAG", "F-B"):
        rows.append(
            [f"{name} - F-C (p, wins)"]
            + [
                f"{num(agg[f'{name} - F-C {b}']['mean'], signed=True)} (p {agg[f'{name} - F-C {b}']['p']:.2e}, "
                f"{agg[f'{name} - F-C {b}']['wins']}/5)"
                for b in BUDGET_LABELS
            ]
        )
    lines = ["## Shared-corpus retraining, seeds 42-46: exact budgets", ""]
    lines += table(["Estimator", *BUDGET_LABELS], rows)
    lines += ["", "## BeneRAG - F-B at exact budgets (seed-matched)", ""]
    lines += table(
        ["Budget", "mean", "pooled 95% CI"],
        [
            [b, num(v["mean"], signed=True), f"[{v['pooled_ci95'][0]:+.4f}, {v['pooled_ci95'][1]:+.4f}]"]
            for b, v in result["budget_comparison_BeneRAG_minus_FB"].items()
        ],
    )
    lines += ["", "## Own validation thresholds", ""]
    own = result["own_threshold_aggregate"]
    lines += table(
        ["Estimator", "F1 mean ± SD", "mean RR"],
        [[n, f"{num(own[n]['F1_mean'])} ± {num(own[n]['F1_sd'])}", num(own[n]["RR_mean"], 3)] for n in OWN_THRESHOLD],
    )
    lines += [
        "",
        "| Comparison | mean ± SD | p | seeds > 0 | per-seed CIs incl. 0 | pooled 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for label, c in result["own_threshold_cis"].items():
        lines.append(
            f"| BeneRAG {label} | {num(c['mean'], signed=True)} ± {num(c['sd'])} | "
            f"{c['p_two_sided']:.4f} | {c['n_positive']}/5 | {c['n_ci_includes_0']}/5 | "
            f"[{c['pooled_ci95'][0]:+.4f}, {c['pooled_ci95'][1]:+.4f}] |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", default=str(protocol_frame_path(PROTOCOL)))
    parser.add_argument(
        "--scores-dir",
        default=str(scores_dir()),
        help="directory with <estimator>_shared_corpus_s<seed>_{val,test}.csv",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out-dir", default=str(protocol_results_dir()))
    args = parser.parse_args()

    parts = split_frame(read_table(args.frame))
    val, test = SplitOutcomes.from_frame(parts["val"]), SplitOutcomes.from_frame(parts["test"])
    sources = {
        name: {
            s: ScoreSource.from_stem(Path(args.scores_dir) / run_stem(ESTIMATORS[name], s, PROTOCOL), name=name)
            for s in args.seeds
        }
        for name in TABLE_G1
    }
    policies = own_threshold_policies(sources, val, test)
    served = budget_served_by_seed(policies, test)
    own = {name: policies[name] for name in OWN_THRESHOLD}
    result = {
        "n_test": len(test.qids),
        "always_rag_f1": float(test.rag.mean()),
        "seeds": args.seeds,
        "budget_aggregate": budget_aggregate(served, "F-C", args.seeds),
        "budget_comparison_BeneRAG_minus_FB": budget_seed_summary(served, "BeneRAG", "F-B", args.seeds),
        "own_threshold_aggregate": own_threshold_aggregate(own, test, "F-C", args.seeds),
        "own_threshold_cis": own_threshold_seed_cis(own, test, "BeneRAG", "F-C", args.seeds),
    }
    write_json(f"{args.out_dir}/shared_corpus_seeds.json", result)
    lines = markdown(result)
    with open(f"{args.out_dir}/shared_corpus_seeds.md", "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
