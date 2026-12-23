"""Appendix C.2 (dataset-specific threshold diagnostic): per-dataset versus pooled validation thresholds.

Seed-42 BeneRAG: the pooled tau and the taus selected on each dataset's validation rows, the test RR of both policies
and the paired F1 and U_call differences (dataset-specific minus pooled) with question-bootstrap CIs.

Reads:  the router frame and the score files benerag_s42 (--scores-dir / --score-map).
Writes: <out-dir>/per_dataset_threshold.{json,md}.

Example:
    python experiments/evaluation/per_dataset_threshold.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.analysis.thresholds import per_dataset_threshold
from benerag.paths import evaluation_dir, run_stem
from benerag.router.frame import SOURCE_DATASETS, load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    registry, stem = registry_from_args(args), run_stem("benerag")
    result = per_dataset_threshold(
        registry.scores(stem, "val", val["qid"]), registry.scores(stem, "test", test["qid"]), val, test
    )
    d, u = result["dF1"], result["dU_call"]
    lines = [
        f"{stem}: tau pooled {result['tau_pooled']:.2f}, per dataset "
        + " / ".join(f"{result['tau_dataset'][ds]:.2f}" for ds in SOURCE_DATASETS)
        + f" (SQuAD / HotpotQA / AdversarialQA); RR {result['RR_pooled']:.4f} vs {result['RR_dataset']:.4f}.",
        f"dF1 {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]; "
        f"dU_call {u['mean']:+.4f} [{u['ci95'][0]:+.4f}, {u['ci95'][1]:+.4f}].",
    ]
    write_result(
        args.out_dir,
        "per_dataset_threshold",
        {"router": stem, **result},
        "Dataset-specific threshold diagnostic",
        lines,
    )


if __name__ == "__main__":
    main()
