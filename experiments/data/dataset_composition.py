"""Table 5 (Appendix A.3): questions and positive-benefit rate P(z_ben = 1) per dataset of the canonical test set.

The pooled row (10,000 questions, 34.51% positive benefit labels) is also the test set of Section 4.1.

Inputs: the canonical router frame (qid, split, dataset, y_benefit).
Outputs: outputs/data/dataset_composition.csv (dataset, n, positive_benefit_rate).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.corpus import dataset_composition
from benerag.io import read_table, write_table
from benerag.paths import canonical_frame_path, output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", type=Path, default=canonical_frame_path())
    parser.add_argument("--out", type=Path, default=output_path("data", "dataset_composition.csv"))
    args = parser.parse_args()
    table = dataset_composition(read_table(args.frame, columns=["qid", "split", "dataset", "y_benefit"]))
    write_table(args.out, table)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
