"""Table 7, Table D.1 controls, Figure 2(a), Appendices D.1-D.2: supervision and trigger diagnostics (Section 4.2).

Every learned estimator (seed 42), the validation RR-matched F-C and the training-free triggers are evaluated at
their own validation operating points on the canonical test split: correctness and benefit AUROC, F1, EM, RR,
U_call and tau.

Reads:  the router frame (outcomes, trigger columns) and the score files of qc, qb, fc, fb and benerag (seed 42).
Writes: <out-dir>/supervision_diagnostics.{json,md}.

Example:
    python experiments/evaluation/supervision_diagnostics.py --score-map score_map.json
"""

from __future__ import annotations

import argparse

from benerag.analysis.diagnostics import supervision_diagnostics, tau_rules
from benerag.analysis.reporting import metric_table, write_result
from benerag.analysis.sources import TRIGGER_COLUMNS, add_input_arguments, registry_from_args
from benerag.paths import evaluation_dir
from benerag.router.frame import EVAL_COLUMNS, load_split

COLUMNS = ["correctness_AUROC", "benefit_AUROC", "EM", "F1", "RR", "U_call", "tau"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    columns = EVAL_COLUMNS + TRIGGER_COLUMNS
    val, test = (load_split(args.frame, split, columns) for split in ("val", "test"))
    rows = supervision_diagnostics(registry_from_args(args), val, test)
    payload = {"rows": rows, "tau_rules": tau_rules(), "n_val": len(val), "n_test": len(test)}
    write_result(
        args.out_dir,
        "supervision_diagnostics",
        payload,
        "Supervision and trigger diagnostics",
        metric_table(rows, COLUMNS),
    )


if __name__ == "__main__":
    main()
