"""Appendix A.1: source-generator inputs, every canonical-split question in corpus order with its 1:5 context.

The three generation jobs (``experiments/generation/generate_branches.py``) read this one table.

Inputs: data/corpus/source_questions.csv, the canonical split, data/contexts/distractor_contexts_dist5.jsonl.
Outputs: data/branches/inputs.parquet (qid, dataset, question, context).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.corpus import read_source_questions, source_inputs
from benerag.io import iter_jsonl, write_table
from benerag.paths import canonical_split_path, distractor_contexts_path, source_inputs_path, source_questions_path
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    parser.add_argument("--out", type=Path, default=source_inputs_path())
    args = parser.parse_args()
    corpus = read_source_questions(args.corpus, ["qid", "dataset", "question"])
    contexts = {str(r["qid"]): r["context"] for r in iter_jsonl(args.contexts)}
    inputs = source_inputs(corpus, read_split(args.split), contexts)
    write_table(args.out, inputs)
    print(f"{len(inputs)} inputs -> {args.out}")


if __name__ == "__main__":
    main()
