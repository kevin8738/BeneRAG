"""Appendix G.4 (and Abstract, Sections 4.1, 4.3, Table D.1 caption): five-seed test evaluation of BeneRAG.

Seeds 42-46 on the canonical test split, each at its validation tau (U_call rule of Appendix C.2): per-seed F1 and
tau, mean and SD of F1, mean RR and U_call, the mean gain over Always RAG with its pooled question-bootstrap CI, the
test benefit-label rate and the seed-42 Q-B threshold of the 200-point linspace rule.

Reads:  the router frame and the score files of benerag for seeds 42-46 and qb_s42 (--scores-dir / --score-map).
Writes: <out-dir>/five_seed_test_evaluation.{json,md}.

Example:
    python experiments/evaluation/five_seed_test_evaluation.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.five_seed_test import SeedEvaluation, five_seed_test_evaluation
from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.paths import evaluation_dir
from benerag.router.frame import load_split


def report_lines(result: SeedEvaluation) -> list[str]:
    per_seed = result["per_seed"].values()
    ci = result["gain_pooled_ci95"]
    f1 = ", ".join(f"{p['F1']:.4f}" for p in per_seed)
    taus = ", ".join(f"{p['tau']:.2f}" for p in per_seed)
    return [
        f"Per-seed BeneRAG F1 {f1}; taus {taus}.",
        f"Mean F1 {result['mean_F1']:.4f} (SD {result['sd_F1']:.4f}), RR {result['mean_RR']:.4f}, U_call "
        f"{result['mean_U_call']:.4f}; gain over Always RAG ({result['always_rag_F1']:.4f}) "
        f"{result['gain_vs_always_rag']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}].",
        f"Test benefit-label rate {result['benefit_label_rate']:.4f}; Q-B linspace tau (seed 42) "
        f"{result['qb_linspace_tau_s42']:.4f}.",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    result = five_seed_test_evaluation(registry_from_args(args), val, test)
    write_result(args.out_dir, "five_seed_test_evaluation", result, "Five-seed test evaluation", report_lines(result))


if __name__ == "__main__":
    main()
