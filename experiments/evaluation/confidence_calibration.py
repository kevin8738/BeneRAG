"""Appendix F.1: verbalized-confidence calibration, calibration of the learned estimator and benefit-label stability.

  (a) verbalized confidence vs correctness of sample 1 on the canonical test questions
  (b) seed-42 BeneRAG sigmoid score vs z_ben: ECE, Brier and the constant-rate Brier
  (c) label stability on all 193,216 train / validation / test records

Reads:  the router frame, the merged branch outputs (--merged) and the score files benerag_s42.
Writes: <out-dir>/confidence_calibration.{json,md}.

Example:
    python experiments/evaluation/confidence_calibration.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from benerag.analysis.confidence import label_stability, score_calibration, verbalized_confidence
from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.io import read_branch_outputs
from benerag.paths import evaluation_dir, merged_branch_outputs_path, run_stem

FRAME_COLUMNS = ["qid", "dataset", "split", "llm_f1", "rag_f1", "y_benefit", "self_confidence_score"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    frame = pd.read_parquet(args.frame, columns=FRAME_COLUMNS)
    frame["qid"] = frame["qid"].astype(str)
    branches = read_branch_outputs(args.merged, frame["qid"])
    test_mask = (frame["split"] == "test").to_numpy()
    test = frame[test_mask].reset_index(drop=True)
    confidence = verbalized_confidence(test, branches[test_mask].reset_index(drop=True),
                                       frame["self_confidence_score"].to_numpy(float))
    calibration = score_calibration(registry_from_args(args).scores(run_stem("benerag"), "test", test["qid"]),
                                    test["y_benefit"].to_numpy(float))
    stability = label_stability(branches, frame["rag_f1"].to_numpy(float))
    y0 = stability.pop("_y0")
    stability["llm_f1_max_abs_diff_vs_frame"] = float(np.abs(y0 - frame["llm_f1"].to_numpy(float)).max())
    result = {"verbalized_confidence": confidence, "estimator_calibration": calibration, "label_stability": stability}
    m, rows, margins = confidence["metrics"], stability["sampling_stability"], stability["margin_changed_share"]
    lines = [f"(a) parse failures {confidence['parse_failures_test']} / {m['n']} (all records "
             f"{confidence['parse_failures_total']} / {confidence['records_total']}); ECE {m['ece']:.4f}; correctness "
             f"AUROC {m['auroc']:.4f}; mean confidence {m['mean_confidence']:.4f} vs accuracy {m['empirical_accuracy']:.4f}.",
             f"(b) BeneRAG seed 42: ECE {calibration['ECE']:.4f}, Brier {calibration['Brier']:.4f}, constant-rate Brier "
             f"{calibration['Brier_constant']:.4f}.",
             "(c) all records: " + "; ".join(f"{a} {100 * r['agreement']:.2f}% (kappa {r['kappa']:.4f})"
                                             for a, r in rows.items())
             + f"; margins 0 / 0.10 change {100 * margins[0.0]:.2f}% / {100 * margins[0.10]:.2f}%;"
             f" answer-form proxy {100 * stability['answer_form_proxy_share']:.2f}% of positive labels."]
    write_result(args.out_dir, "confidence_calibration", result, "Confidence calibration and label stability", lines)


if __name__ == "__main__":
    main()
