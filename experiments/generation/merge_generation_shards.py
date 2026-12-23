"""Table 4 / Appendix H.1 and Appendix I.1: merge the shard outputs of one target-generator job into one JSONL.

Records follow the order of the generator inputs; a duplicate or missing qid raises. Used for the open-weight targets
(``generate_branches.py --generator llama|phi|exaone --shard i/n``); branch generators read their shards directly.

Inputs:  --inputs (the generator inputs, which define the row order) and --shards (shard JSONL files)
Outputs: --out (merged JSONL)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.generation.hf import merge_outputs, read_inputs
from benerag.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="the generator inputs (defines the row order)")
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--set", help="keep only input rows of this set")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_inputs(args.inputs)
    if args.set:
        rows = rows[rows["set"].eq(args.set)]
    write_jsonl(args.out, merge_outputs(args.shards, rows["qid"].tolist()))


if __name__ == "__main__":
    main()
