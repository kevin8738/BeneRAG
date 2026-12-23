"""Appendix F.1 and Section 4.2: confidence contribution to Table 11 (full input minus question + samples).

Seed-42 BeneRAG with the full input versus the run trained without the confidence line (tag txt-qs): the
full-minus-without differences of benefit AUROC and harm AUROC with paired question-bootstrap CIs (B = 10,000,
seed 42).

Reads:  the router frame and the test score files benerag_s42 and benerag_txt-qs_s42 (--scores-dir / --score-map).
Writes: <out-dir>/confidence_ablation.{json,md}.

Example:
    python experiments/evaluation/confidence_ablation.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.confidence import confidence_ablation
from benerag.analysis.reporting import markdown_table, write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.paths import evaluation_dir, run_stem
from benerag.router.frame import load_split

FULL, WITHOUT_CONFIDENCE = run_stem("benerag"), run_stem("benerag", tag="txt-qs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    test = load_split(args.frame, "test")
    registry = registry_from_args(args)
    result = confidence_ablation(
        test, registry.scores(FULL, "test", test["qid"]), registry.scores(WITHOUT_CONFIDENCE, "test", test["qid"])
    )
    lines = markdown_table(
        ["Full - without confidence", "mean", "95% CI"],
        [[k, v["mean"], v["ci95"]] for k, v in result.items()],
        signed=True,
    )
    write_result(
        args.out_dir,
        "confidence_ablation",
        {"runs": [FULL, WITHOUT_CONFIDENCE], **result},
        "Confidence-input ablation",
        lines,
    )


if __name__ == "__main__":
    main()
