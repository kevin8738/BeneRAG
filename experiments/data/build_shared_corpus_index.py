"""Appendix H.3 and Table 3: the shared-corpus BM25 index over the 20,879 distinct SQuAD v1.1 passages.

The shared-corpus questions are the 82,759 SQuAD v1.1 questions of the canonical split (62,849 / 15,492 / 4,418), each
keeping its canonical split label; the index holds their distinct source passages in first-occurrence order.

Inputs: data/corpus/source_questions.csv, the canonical split.
Outputs: data/shared_corpus/{squad_questions,corpus_units}_passage.parquet, bm25_matrix_passage.npz,
bm25_terms_passage.npy, bm25_meta_passage.json (index size and BM25 parameters).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from benerag.data import shared_corpus as sc
from benerag.data.corpus import read_source_questions
from benerag.io import write_json, write_table
from benerag.paths import canonical_split_path, shared_corpus_dir, source_questions_path
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--out-dir", type=Path, default=shared_corpus_dir())
    args = parser.parse_args()
    questions, passages = sc.squad_questions_and_passages(read_source_questions(args.corpus), read_split(args.split))
    if (len(questions), len(passages)) != (sc.N_SQUAD_QUESTIONS, sc.N_PASSAGES):
        raise ValueError(f"unexpected SQuAD rows / passages: {len(questions)} / {len(passages)}")
    units = passages.rename(columns={"source_document": "text"})
    units.insert(0, "unit_id", units["passage_id"].to_numpy())
    matrix, terms = sc.build_bm25_matrix(units["text"].tolist())
    out = args.out_dir
    write_table(out / sc.QUESTIONS_FILE, questions)
    write_table(out / sc.UNITS_FILE, units)
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / sc.MATRIX_FILE, matrix)
    np.save(out / sc.TERMS_FILE, terms, allow_pickle=False)
    write_json(out / "bm25_meta_passage.json", sc.index_metadata(matrix, terms))


if __name__ == "__main__":
    main()
