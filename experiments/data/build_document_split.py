"""Appendix E.2: the document-disjoint 8:1:1 split, every source document in exactly one of train / val / test.

The questions are the canonical-split questions in corpus order (the router-frame order); their source documents are
taken in first-occurrence order and permuted with ``default_rng(42)``; 80% of the documents are train, 10% val and 10%
test (154,265 / 19,593 / 19,358 questions). Retrain with
``experiments/router/train_router.py --split-map <out> --tag docsplit``.

Inputs: data/corpus/source_questions.csv, the canonical split.
Outputs: data/corpus/document_disjoint_split.csv (qid, split in corpus order).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.corpus import read_source_questions, split_rows
from benerag.io import write_table
from benerag.paths import canonical_split_path, document_split_path, source_questions_path
from benerag.router.frame import document_disjoint_split, read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--out", type=Path, default=document_split_path())
    args = parser.parse_args()
    rows = split_rows(read_source_questions(args.corpus, ["qid", "source_document"]), read_split(args.split))
    split = document_disjoint_split(rows["qid"], rows["source_document"])
    write_table(args.out, split)
    print(split["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
