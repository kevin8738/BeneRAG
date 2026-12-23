"""Appendix I.1: the 120 illustrative source-generator errors, 20 per (error type, dataset), drawn with seed 42.

Inputs:  --cases cases_qwen35.csv of error_taxonomy.py (source-generator case frame)
Outputs: --out sample120.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.analysis.errors import sample_error_cases
from benerag.paths import errors_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--cases",
        type=Path,
        default=errors_dir("taxonomy", "cases_qwen35.csv"),
        help="source-generator case frame written by experiments/errors/error_taxonomy.py",
    )
    ap.add_argument("--out", type=Path, default=errors_dir("sample120.csv"))
    args = ap.parse_args()
    cases = pd.read_csv(args.cases, dtype={"qid": str}, encoding="utf-8-sig", keep_default_na=False)
    sample = sample_error_cases(cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{len(sample)} examples -> {args.out}", sample.groupby(["error_router", "dataset"]).size().to_dict())


if __name__ == "__main__":
    main()
