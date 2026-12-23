"""Appendix I.1 conflicting-evidence rule: own-document provenance of each displayed context chunk (CPU).

Rebuilds the query-specific 1:5 BM25 distractor context of every canonical test question step by step, checks that
it equals the cached context, and records for each of the three displayed chunks whether it is an own-document chunk
and which part of it is visible within the 700-character truncation.

Inputs:  --corpus base corpus (qid, dataset, question, source_document); --contexts distractor contexts JSONL;
         --split canonical split
Outputs: --out chunk_provenance.jsonl (read by error_taxonomy.py --provenance)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.analysis.error_taxonomy import chunk_provenance, read_contexts
from benerag.io import write_jsonl
from benerag.paths import (
    canonical_split_path,
    distractor_contexts_path,
    errors_dir,
    source_questions_path,
)
from benerag.router.frame import canonical_qids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--corpus",
        type=Path,
        default=source_questions_path(),
        help="CSV with qid, dataset, question, source_document for every corpus row",
    )
    ap.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    ap.add_argument("--split", type=Path, default=canonical_split_path())
    ap.add_argument("--out", type=Path, default=errors_dir("chunk_provenance.jsonl"))
    args = ap.parse_args()
    qids = canonical_qids(args.split)
    corpus = pd.read_csv(
        args.corpus, usecols=pd.Index(["qid", "dataset", "question", "source_document"]), dtype={"qid": str}
    )
    shown = chunk_provenance(corpus, qids, read_contexts(args.contexts, qids))
    write_jsonl(args.out, ({"qid": q, "shown": [list(x) for x in shown[q]]} for q in qids))
    print(f"{len(qids)} contexts rebuilt and identical to the cache -> {args.out}")


if __name__ == "__main__":
    main()
