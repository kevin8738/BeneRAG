"""Appendix B.1: the canonical 1:5 BM25 hard-distractor contexts of every source question.

Pools are drawn per dataset from all of the dataset's source documents; ``--qids-file`` limits the output to some
questions (one qid per line) without changing any context.

Inputs: data/corpus/source_questions.csv.
Outputs: data/contexts/distractor_contexts_dist5.jsonl (qid, context, n_own, n_dist), dataset by dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.corpus import POOL_COLUMNS, read_source_questions
from benerag.data.distractors import corpus_contexts
from benerag.io import write_jsonl
from benerag.paths import distractor_contexts_path, source_questions_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--out", type=Path, default=distractor_contexts_path())
    parser.add_argument("--workers", type=int, default=1, help="processes (the output does not depend on it)")
    parser.add_argument("--qids-file", type=Path, help="only these questions")
    args = parser.parse_args()
    qids = None
    if args.qids_file:
        qids = [line.strip() for line in args.qids_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = read_source_questions(args.corpus, POOL_COLUMNS)
    write_jsonl(args.out, corpus_contexts(corpus, args.workers, qids))


if __name__ == "__main__":
    main()
