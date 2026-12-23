"""Table 15 input: canonical test retrieval rates of the accounted methods (CPU).

BeneRAG with K = 1, 3 and 5 samples from the sample-count table of Table 13
(``experiments/evaluation/retrained_variants.py sample_count``); Adaptive-RAG, SKR, SeaKR and Rowen from the
canonical comparison of Table D.1 (``experiments/evaluation/canonical_comparison.py``).

Inputs:  --comparison canonical_comparison.json; --sample-count sample_count.json
Outputs: --out retrieval_rates.json (read by token_accounting.py --rates)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.cost.accounting import retrieval_rates
from benerag.io import read_json, write_json
from benerag.paths import cost_dir, evaluation_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparison", type=Path, default=evaluation_dir("canonical_comparison.json"))
    parser.add_argument("--sample-count", type=Path, default=evaluation_dir("sample_count.json"))
    parser.add_argument("--out", type=Path, default=cost_dir("retrieval_rates.json"))
    args = parser.parse_args()
    rates = retrieval_rates(read_json(args.comparison), read_json(args.sample_count))
    write_json(args.out, rates)
    print(rates)


if __name__ == "__main__":
    main()
