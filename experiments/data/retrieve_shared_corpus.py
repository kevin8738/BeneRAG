"""Appendix H.3: top-10 shared-corpus passages of every SQuAD question and the test retrieval statistics.

Test passage Recall@1/3/5/10 is 0.514 / 0.636 / 0.682 / 0.732 and the top-3 answer containment 0.652.

Inputs: the index written by experiments/data/build_shared_corpus_index.py.
Outputs: <index-dir>/retrieval_passage.parquet (qid, split, passage_ids, scores; read by choose_context_budget.py,
the protocol inputs and the cost scripts) and retrieval_stats_passage.json (test Recall@k and containment).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.data import shared_corpus as sc
from benerag.io import write_json, write_table
from benerag.paths import shared_corpus_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, default=shared_corpus_dir())
    args = parser.parse_args()
    questions = pd.read_parquet(args.index_dir / sc.QUESTIONS_FILE)
    retrieval = sc.retrieve_questions(sc.SharedRetriever.load(args.index_dir), questions)
    write_table(args.index_dir / sc.RETRIEVAL_FILE, retrieval)
    stats = sc.retrieval_statistics(questions, retrieval, sc.load_passages(args.index_dir))
    write_json(args.index_dir / "retrieval_stats_passage.json", stats)
    print({k: round(v, 3) for k, v in stats.items()})


if __name__ == "__main__":
    main()
