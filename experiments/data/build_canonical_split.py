"""Appendix A.3: the canonical train / validation / test split (146,572 / 36,644 / 10,000 questions), seed 42.

The split is stratified by the Qwen2.5 benefit labels (Appendix A.3): a stratified 80:20 train/test split of the
229,021 source questions, a stratified 80:20 train/val split of the training part and a stratified 10,000-question
sample of the test part (``benerag.data.corpus.stratified_split``). The resulting qid list is committed as
``splits/canonical_split.csv`` and every step reads that list; this script documents the draw and checks it:
given the labels it rewrites the list and reports whether it equals the committed one.

Inputs: --labels, a CSV with ``qid, y_benefit`` for every source question in corpus order.
Outputs: --out (``qid, split`` sorted by qid); the comparison with splits/canonical_split.csv is printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.data.corpus import read_split_labels, stratified_split, write_split
from benerag.paths import canonical_split_path, output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True, help="CSV with qid and y_benefit in corpus order")
    parser.add_argument("--out", type=Path, default=output_path("data", "canonical_split.csv"))
    parser.add_argument("--committed", type=Path, default=canonical_split_path())
    args = parser.parse_args()
    split = stratified_split(read_split_labels(args.labels))
    write_split(args.out, split)
    print(split["split"].value_counts().to_dict())
    if args.committed.exists():
        committed = pd.read_csv(args.committed, dtype=str)
        print(f"same qids, order and splits as {args.committed}: {split.equals(committed)}")


if __name__ == "__main__":
    main()
