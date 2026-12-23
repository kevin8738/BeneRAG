"""Figure 2(c) and Appendix G.3: decision-threshold sweep of the seed-42 BeneRAG estimator.

The validation-selected tau* uses the threshold rule of Appendix C.2 (first maximizer of validation U_call on
0.02, ..., 0.94); the test sweep runs over thresholds 0..1 in steps of 0.01 and reports alpha = 0.05 / 0.1 / 0.2.

Reads:  the router frame and the score files benerag_s42 (--scores-dir / --score-map).
Writes: <out-dir>/threshold_sweep.{json,md}.

Example:
    python experiments/evaluation/threshold_sweep.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.reporting import markdown_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.analysis.threshold_sweep import ALPHAS, threshold_sweep
from benerag.paths import evaluation_dir, run_stem
from benerag.policy import select_threshold
from benerag.router.frame import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    registry = registry_from_args(args)
    stem = run_stem("benerag")
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    tau = select_threshold(registry.scores(stem, "val", val["qid"]), val["llm_f1"], val["rag_f1"])
    sweep = threshold_sweep(
        registry.scores(stem, "test", test["qid"]), test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float), tau
    )
    lines = [
        f"tau* {sweep['tau_star']}: F1 {sweep['F1_at_tau_star']:.4f}, RR {sweep['RR_at_tau_star']:.4f}; "
        f"sweep peak F1 {sweep['peak_F1']:.4f} at RR {sweep['peak_RR']:.4f} (tau {sweep['peak_tau']}).",
        "",
    ]
    rows = []
    for alpha in ALPHAS:
        row = sweep[f"alpha_{alpha:g}"]
        if not isinstance(row, dict):
            raise TypeError(f"expected a sweep row for alpha={alpha}")
        rows.append([alpha, *row.values()])
    lines += markdown_table(["alpha", "best tau", "best U_call", "U_call at tau*"], rows)
    write_result(args.out_dir, "threshold_sweep", {"router": stem, **sweep}, "Decision-threshold sweep", lines)


if __name__ == "__main__":
    main()
