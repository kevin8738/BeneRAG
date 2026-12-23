"""Appendix B.1: candidate-pool statistics of the canonical contexts on the test questions.

Own-document chunks per question (the source chunks before distractor injection), candidate-pool size over own chunks
(about six times) and the share of questions whose top-3 context differs from the distractor-free top-3 (91.7%).

Inputs: data/corpus/source_questions.csv, data/contexts/distractor_contexts_dist5.jsonl, the canonical split.
Outputs: outputs/data/pool_statistics.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.corpus import POOL_COLUMNS, read_source_questions
from benerag.data.distractors import pool_statistics
from benerag.io import iter_jsonl, write_json
from benerag.paths import canonical_split_path, distractor_contexts_path, output_path, source_questions_path
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--out", type=Path, default=output_path("data", "pool_statistics.json"))
    args = parser.parse_args()
    qids = {q for q, s in read_split(args.split).items() if s == "test"}
    records = [r for r in iter_jsonl(args.contexts) if r["qid"] in qids]
    stats = pool_statistics(records, read_source_questions(args.corpus, POOL_COLUMNS).set_index("qid"))
    write_json(args.out, stats)
    print(stats)


if __name__ == "__main__":
    main()
