"""Appendix H.8 and Tables H.4 / H.5: BGE-mined candidate pools and their dense top-3 contexts.

``mine``  BGE-mined pools for the test questions (frame order) or the train + validation questions;
``rank``  dense top-3 contexts of the mined pools.
Pools use all source documents of each dataset, exactly as the canonical builder of Appendix B.1.

Inputs: data/corpus/source_questions.csv, the canonical router frame (question order and split).
Outputs: <out-dir>/<part>/pools.jsonl and <out-dir>/<part>/contexts.jsonl.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from benerag.data import dense
from benerag.data.chunking import document_chunks
from benerag.data.corpus import POOL_COLUMNS, read_source_questions
from benerag.data.distractors import NO_DOCUMENT, dataset_pool, distinct_documents, mine_distractors
from benerag.io import iter_jsonl, read_table, write_jsonl
from benerag.paths import bge_pool_dir, canonical_frame_path, source_questions_path

PARTS = {"test": ("test",), "trainval": ("train", "val")}


def questions_for(corpus: pd.DataFrame, frame_path: Path, part: str) -> pd.DataFrame:
    """Corpus rows of the frame's questions in this part, in frame order."""
    frame = read_table(frame_path, columns=["qid", "split"])
    qids = frame.loc[frame["split"].isin(PARTS[part]), "qid"]
    return corpus.drop_duplicates("qid").set_index("qid").loc[qids].reset_index()


def mine(corpus: pd.DataFrame, questions: pd.DataFrame, model) -> Iterator[dict]:
    """BGE-mined pool records, dataset by dataset (sorted names), questions in frame order within a dataset."""
    for name, rows in corpus.groupby("dataset"):
        todo = questions[questions["dataset"].eq(name)].reset_index(drop=True)
        if todo.empty:
            continue
        pool = dataset_pool(distinct_documents(rows))
        pool_tensor = dense.encode_pool_tensor(model, pool.chunks)
        for start in range(0, len(todo), dense.QUESTION_BLOCK):
            block = todo.iloc[start : start + dense.QUESTION_BLOCK]
            sims = dense.bge_pool_scores(model, pool_tensor, block["question"].tolist())
            for r, scores in zip(block.itertuples(index=False), sims, strict=True):
                own = document_chunks(r.source_document)
                doc_id = pool.doc_index.get(r.source_document, NO_DOCUMENT)
                _, distractors = mine_distractors(pool, scores, len(own), doc_id, set(own)) if own else (None, [])
                candidates = own + [pool.chunks[j] for j in distractors]
                yield dense.pool_record(r.qid, candidates, len(own))


def rank(pools_path: Path, questions: pd.DataFrame, model, batch: int = 128) -> Iterator[dict]:
    """Dense context records of stored pools, questions in the given order."""
    pools = {r["qid"]: r for r in iter_jsonl(pools_path)}
    ranker = dense.DenseRanker(model)
    for start in range(0, len(questions), batch):
        group = questions.iloc[start : start + batch]
        yield from ranker.rank([pools[q] for q in group["qid"]], group["question"].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["mine", "rank"], required=True)
    parser.add_argument("--part", choices=sorted(PARTS), default="test")
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--frame", type=Path, default=canonical_frame_path())
    parser.add_argument("--out-dir", type=Path, default=bge_pool_dir())
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    corpus = read_source_questions(args.corpus, POOL_COLUMNS)
    questions = questions_for(corpus, args.frame, args.part)
    model = dense.load_encoder(args.device)
    out = args.out_dir / args.part
    if args.stage == "mine":
        write_jsonl(out / "pools.jsonl", mine(corpus, questions, model))
        return
    write_jsonl(out / "contexts.jsonl", rank(out / "pools.jsonl", questions, model))


if __name__ == "__main__":
    main()
