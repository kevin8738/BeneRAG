"""Appendix D.4 and the information-need rows of Table D.1: evaluate the information-need routers (CPU).

Probability router: parsed responses per split, threshold on validation, test F1 / RR / U_call, benefit AUROC and
exact-budget F1 at 30/50/70%. Yes/No router: test F1 / RR / U_call of its own decisions. Comparators (default
BeneRAG seed 42) are routers given as score stems whose exact-budget F1 is reported next to the probability router.

Inputs:  --frame canonical router frame; --generations directory with gen_{val,test}.jsonl of info_need_generate.py;
         --comparator NAME=STEM router score files <stem>_{val,test}.csv
Outputs: --out info_need_summary.json

Example:
  python experiments/baselines/info_need_evaluate.py --comparator BeneRAG=outputs/router/scores/benerag_s42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.baselines import info_need
from benerag.baselines.canonical import BaselineInputs, evaluate_baselines, info_need_raw
from benerag.io import ScoreSource, write_json
from benerag.labels import benefit_label
from benerag.metrics import benefit_auroc
from benerag.paths import baselines_dir, canonical_frame_path, run_stem, score_stem
from benerag.policy import BUDGETS, budget_label, exact_budget_masks
from benerag.router.frame import load_split


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--generations", type=Path, default=baselines_dir("info_need"),
                    help="directory with gen_val.jsonl and gen_test.jsonl")
    ap.add_argument("--comparator", action="append", default=None, metavar="NAME=STEM",
                    help="router score stem <stem>_{val,test}.csv (repeatable)")
    ap.add_argument("--out", type=Path, default=baselines_dir("info_need", "info_need_summary.json"))
    return ap.parse_args()


def budget_f1(scores: np.ndarray, test: pd.DataFrame) -> dict[str, float]:
    """F1 at each exact budget (Appendix D.1)."""
    llm, rag = test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float)
    return {budget_label(b): float(np.where(mask, rag, llm).mean())
            for b, mask in exact_budget_masks(scores, BUDGETS).items()}


def main() -> None:
    args = parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    results = evaluate_baselines(BaselineInputs(info_need=args.generations), val, test,
                                 ("info_need_probability", "info_need_yes_no"))
    prob, yes_no = results["info_need_probability"], results["info_need_yes_no"]
    raw = {split: info_need_raw(args.generations, split, frame["qid"], "prob_raw")
           for split, frame in (("val", val), ("test", test))}
    test_scores = info_need.probability_scores(raw["test"])
    report = {"tau": prob.tau,
              "probability_router": {**prob.metrics(), "benefit_AUROC": benefit_auroc(
                  benefit_label(test["llm_f1"], test["rag_f1"]), test_scores)},
              "yes_no_router": yes_no.metrics(),
              "probability_parsed": {split: {"n": len(values),
                                             "parsed": int(sum(info_need.parse_probability(r) is not None
                                                               for r in values))}
                                     for split, values in raw.items()},
              "exact_budget_F1": {"router": budget_f1(test_scores, test)}}
    for spec in args.comparator or [f"BeneRAG={score_stem(run_stem('benerag'))}"]:
        name, stem = spec.split("=", 1)
        report["exact_budget_F1"][name] = budget_f1(ScoreSource.from_stem(stem).load("test", test["qid"]), test)
    write_json(args.out, report)
    print(f"tau {prob.tau}  probability router F1 {report['probability_router']['F1']:.4f} "
          f"RR {report['probability_router']['RR']:.4f}  Yes/No RR {report['yes_no_router']['RR']:.4f}")


if __name__ == "__main__":
    main()
