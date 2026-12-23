"""Query-specific hard-distractor candidate pools and their top-k contexts (Appendix B.1).

Pool. For each dataset a fixed pool of at most 20,000 chunks is drawn: the dataset's distinct source documents
(first-occurrence order in the source corpus) are permuted with ``default_rng(42)`` and chunked in that order until
the pool is full (truncated to exactly 20,000). Each pool chunk keeps its owning document and paragraph.

Context of a question. The pool chunks of the question's own document are excluded, the ``ratio x n_own``
best-scoring pool chunks are taken with ``np.argpartition`` (BM25 against the question by default, BGE cosine for the
BGE-mined pools of Appendix H.8), chunks equal to an own chunk are dropped, and the candidate pool is the own chunks
followed by these distractors. The context is the BM25 top-k of the candidate pool (stable order on ties), joined by
blank lines and cut to ``max_chars`` characters. The canonical contexts use ratio 5 (five distractors per own chunk),
top-3 and 700 characters; the variants of Tables 6, 19 and 20 (``benerag.protocols.pool_contexts``) change chunking,
ratio, k and length.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from benerag.data.chunking import (
    CANONICAL_CHUNKING,
    CONTEXT_CHARS,
    CONTEXT_SEPARATOR,
    TOP_K,
    ChunkingSpec,
    bm25_tokens,
    chunk_document,
    document_chunks,
    own_document_context,
    rank_by_score,
)

if TYPE_CHECKING:
    from rank_bm25 import BM25Okapi

POOL_SIZE = 20_000
POOL_SEED = 42
DISTRACTORS_PER_OWN_CHUNK = 5
NO_DOCUMENT = -1


@dataclass
class DistractorPool:
    """The fixed pool of one dataset: chunk texts, owning document index, source paragraph and the BM25 index."""

    chunks: list[str]
    owners: np.ndarray
    paragraphs: list[str]
    doc_index: dict
    bm25: BM25Okapi | None

    def scores(self, question: object) -> np.ndarray:
        """BM25 score of every pool chunk for a question."""
        if self.bm25 is None:
            raise ValueError("BM25 scoring requires an indexed distractor pool")
        return self.bm25.get_scores(bm25_tokens(question))


def distinct_documents(rows: pd.DataFrame) -> list:
    """Distinct ``source_document`` values of a dataset in first-occurrence order."""
    return rows.drop_duplicates("source_document")["source_document"].tolist()


def dataset_pool(
    documents: Sequence, chunking: ChunkingSpec = CANONICAL_CHUNKING, size: int = POOL_SIZE, seed: int = POOL_SEED
) -> DistractorPool:
    """Pool of ``size`` chunks from a seeded permutation of the distinct documents (first-occurrence order)."""
    from rank_bm25 import BM25Okapi

    docs = list(dict.fromkeys(documents))
    chunks: list[str] = []
    owners: list[int] = []
    paragraphs: list[str] = []
    for doc_index in np.random.default_rng(seed).permutation(len(docs)):
        doc_chunks, doc_paragraphs = chunk_document(docs[doc_index], chunking)
        chunks.extend(doc_chunks)
        paragraphs.extend(doc_paragraphs)
        owners.extend([int(doc_index)] * len(doc_chunks))
        if len(chunks) >= size:
            break
    chunks, owners, paragraphs = chunks[:size], owners[:size], paragraphs[:size]
    return DistractorPool(
        chunks=chunks,
        owners=np.asarray(owners),
        paragraphs=paragraphs,
        doc_index={d: i for i, d in enumerate(docs)},
        bm25=BM25Okapi([bm25_tokens(c) for c in chunks]),
    )


def mine_distractors(
    pool: DistractorPool,
    scores: np.ndarray,
    n_own: int,
    excluded_owner: int,
    filtered: set[str],
    ratio: int = DISTRACTORS_PER_OWN_CHUNK,
) -> tuple[np.ndarray, list[int]]:
    """(the ``ratio x n_own`` best pool indices outside the excluded document, those whose text is not filtered)."""
    masked = np.where(pool.owners == excluded_owner, -np.inf, np.asarray(scores, dtype=np.float64))
    take = min(ratio * n_own, len(masked))
    candidates = np.argpartition(-masked, take - 1)[:take]
    return candidates, [int(j) for j in candidates if pool.chunks[j] not in filtered]


@dataclass
class ContextAssembly:
    """Candidate pool of one question and the context chosen from it."""

    pool: list[str]
    sources: list[int]
    candidates: np.ndarray
    top: list[int]
    context: str
    max_chars: int

    @property
    def n_own(self) -> int:
        """Number of own-document chunks (the first entries of the pool)."""
        return sum(s == NO_DOCUMENT for s in self.sources)

    def visible(self) -> list[bool]:
        """Whether each top chunk starts before the character cut (i.e. shows in the context)."""
        flags, position = [], 0
        for j in self.top:
            flags.append(position < self.max_chars)
            position += len(self.pool[j]) + len(CONTEXT_SEPARATOR)
        return flags

    def shown(self) -> list[tuple[bool, str]]:
        """Per top chunk: whether it comes from the own document, and its text visible within the cut."""
        joined = CONTEXT_SEPARATOR.join(self.pool[j] for j in self.top)
        out, position = [], 0
        for j in self.top:
            end = position + len(self.pool[j])
            out.append(
                (j < self.n_own, joined[position : min(end, self.max_chars)] if position < self.max_chars else "")
            )
            position = end + len(CONTEXT_SEPARATOR)
        return out


def assemble_context(
    pool: DistractorPool,
    own_chunks: list[str],
    question: object,
    excluded_owner: int,
    filtered: set[str] | None = None,
    pool_scores: np.ndarray | None = None,
    ratio: int = DISTRACTORS_PER_OWN_CHUNK,
    top_k: int = TOP_K,
    max_chars: int = CONTEXT_CHARS,
) -> ContextAssembly:
    """Own chunks plus mined distractors, re-ranked by BM25; the top-k joined and cut."""
    from rank_bm25 import BM25Okapi

    scores = pool.scores(question) if pool_scores is None else pool_scores
    filtered = set(own_chunks) if filtered is None else filtered
    candidates, distractors = mine_distractors(pool, scores, len(own_chunks), excluded_owner, filtered, ratio)
    texts = own_chunks + [pool.chunks[j] for j in distractors]
    ranking = BM25Okapi([bm25_tokens(c) for c in texts]).get_scores(bm25_tokens(question))
    top = rank_by_score(ranking)[:top_k]
    return ContextAssembly(
        pool=texts,
        sources=[NO_DOCUMENT] * len(own_chunks) + distractors,
        candidates=candidates,
        top=top,
        context=CONTEXT_SEPARATOR.join(texts[j] for j in top)[:max_chars],
        max_chars=max_chars,
    )


def context_record(pool: DistractorPool, qid: str, question: object, document: object) -> dict:
    """Stored canonical context record: ``qid``, ``context`` and, for questions with a document, ``n_own`` /
    ``n_dist``."""
    own = document_chunks(document)
    if not own:
        return {"qid": qid, "context": ""}
    assembly = assemble_context(pool, own, question, pool.doc_index.get(document, NO_DOCUMENT))
    return {"qid": qid, "context": assembly.context, "n_own": len(own), "n_dist": len(assembly.pool) - len(own)}


_WORKER: dict[str, DistractorPool] = {}


def _init_worker(pool: DistractorPool) -> None:
    _WORKER["pool"] = pool


def _worker_record(payload: tuple) -> dict:
    return context_record(_WORKER["pool"], *payload)


def context_payloads(rows: pd.DataFrame) -> list[tuple]:
    """(qid, question, source_document) per row."""
    return list(zip(rows["qid"], rows["question"], rows["source_document"], strict=True))


def dataset_contexts(
    dataset_rows: pd.DataFrame, targets: pd.DataFrame | None = None, workers: int = 1
) -> Iterator[dict]:
    """Context records for ``targets`` (default: every row) with the pool drawn from ``dataset_rows``.

    ``dataset_rows`` must hold one dataset (columns ``qid``, ``question``, ``source_document``); records are yielded
    in target row order and do not depend on ``workers``.
    """
    pool = dataset_pool(distinct_documents(dataset_rows))
    payloads = context_payloads(dataset_rows if targets is None else targets)
    if workers <= 1:
        yield from (context_record(pool, *p) for p in payloads)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(pool,)) as ex:
        yield from ex.map(_worker_record, payloads, chunksize=32)


def pool_statistics(records: Iterable[dict], corpus: pd.DataFrame) -> dict:
    """Appendix B.1 statistics: own chunks per question (the source chunks before distractor injection), candidate-pool
    size over own chunks (the pool is about six times the source-only pool), and the share of questions whose top-3
    context differs from the distractor-free (own-document) top-3 (``corpus`` indexed by qid)."""
    records = list(records)
    own = np.array([r["n_own"] for r in records])
    pool = own + np.array([r["n_dist"] for r in records])
    changed = sum(
        own_document_context(corpus.at[r["qid"], "source_document"], corpus.at[r["qid"], "question"]) != r["context"]
        for r in records
    )
    return {
        "questions": len(records),
        "own_chunks_median": float(np.median(own)),
        "own_chunks_min": int(own.min()),
        "own_chunks_max": int(own.max()),
        "pool_over_own_mean": float((pool / own).mean()),
        "top3_changed_share": changed / len(records),
    }


def corpus_contexts(corpus: pd.DataFrame, workers: int = 1, qids: Iterable[str] | None = None) -> Iterator[dict]:
    """Context records for the whole corpus, dataset by dataset (sorted names), rows in corpus order.

    ``qids`` restricts the output to those questions; pools are always drawn from the full dataset groups.
    """
    wanted = None if qids is None else set(qids)
    for _, rows in corpus.groupby("dataset"):
        targets = rows if wanted is None else rows[rows["qid"].isin(wanted)]
        if not targets.empty:
            yield from dataset_contexts(rows, targets, workers)
