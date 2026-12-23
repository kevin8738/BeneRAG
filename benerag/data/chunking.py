"""Chunking of source documents and the BM25 top-3 context rule of Appendix B.1.

A document is split into paragraphs at blank lines. Each paragraph becomes its sentences when it has 2-16 sentences
and at most 840 characters, a single chunk when it has at most 420 characters, and otherwise 420-character windows with
a 280-character stride (at most 16 windows). A context is the top-3 chunks of a pool under BM25Okapi (lower-cased
whitespace tokens, ties kept in pool order), joined by blank lines and cut to 700 characters. The distractor-free
context (Appendix H.5, Table 21) applies the same rule to the chunks of the question's own source document.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

WINDOW_CHARS = 420
STRIDE_CHARS = 280
MAX_WINDOWS = 16
TOP_K = 3
CONTEXT_CHARS = 700
CONTEXT_SEPARATOR = "\n\n"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_text_windows(text: object, window: int = WINDOW_CHARS, stride: int = STRIDE_CHARS,
                       max_windows: int = MAX_WINDOWS) -> list[str]:
    """Chunks of one paragraph: its sentences, the paragraph itself, or overlapping character windows."""
    text = str(text).strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    if 1 < len(sentences) <= max_windows and len(text) <= window * 2:
        return sentences
    if len(text) <= window:
        return [text]
    windows: list[str] = []
    start = 0
    while start < len(text) and len(windows) < max_windows:
        chunk = text[start:start + window].strip()
        if chunk:
            windows.append(chunk)
        if start + window >= len(text):
            break
        start += stride
    return windows


def document_parts(document: object) -> list[str]:
    """Paragraphs of a document: its non-empty blank-line separated blocks, stripped."""
    text = "" if document is None else str(document).strip()
    return [p.strip() for p in text.split("\n\n") if p.strip()]


@dataclass(frozen=True)
class ChunkingSpec:
    """Sentence / window chunking of a document paragraph (the Table 6 variants change window and stride)."""

    window: int = WINDOW_CHARS
    stride: int = STRIDE_CHARS
    max_windows: int = MAX_WINDOWS


CANONICAL_CHUNKING = ChunkingSpec()


def chunk_document(document: object, chunking: ChunkingSpec = CANONICAL_CHUNKING) -> tuple[list[str], list[str]]:
    """Chunks of a document and, aligned with them, the paragraph each chunk comes from."""
    chunks, paragraphs = [], []
    for paragraph in document_parts(document):
        pieces = split_text_windows(paragraph, chunking.window, chunking.stride, chunking.max_windows)
        chunks.extend(pieces)
        paragraphs.extend([paragraph] * len(pieces))
    return chunks, paragraphs


def document_chunks(document: object, chunking: ChunkingSpec = CANONICAL_CHUNKING) -> list[str]:
    """Chunks of a document in paragraph order."""
    return chunk_document(document, chunking)[0]


def bm25_tokens(text: object) -> list[str]:
    """BM25 tokenization: lower-cased whitespace split."""
    return str(text).lower().split()


def bm25_scores(chunks: Sequence[str], question: object) -> np.ndarray:
    """BM25Okapi scores of the question against each chunk (an index over ``chunks`` only)."""
    from rank_bm25 import BM25Okapi

    return BM25Okapi([bm25_tokens(c) for c in chunks]).get_scores(bm25_tokens(question))


def rank_by_score(scores: Sequence[float]) -> list[int]:
    """Indices by descending score; equal scores keep their original order."""
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def join_context(chunks: Sequence[str], ranking: Sequence[int], top_k: int = TOP_K,
                 max_chars: int = CONTEXT_CHARS) -> str:
    """The first ``top_k`` ranked chunks joined by blank lines and cut to ``max_chars`` characters."""
    return CONTEXT_SEPARATOR.join(chunks[i] for i in ranking[:top_k])[:max_chars]


def bm25_ranking(chunks: Sequence[str], question: object) -> list[int]:
    """BM25 ranking of a pool for one question (empty pool gives an empty ranking)."""
    return rank_by_score(bm25_scores(chunks, question)) if chunks else []


def own_document_context(document: object, question: object, top_k: int = TOP_K,
                         max_chars: int = CONTEXT_CHARS) -> str:
    """Distractor-free context (Appendix H.5): BM25 top-k over the chunks of the question's own source document."""
    chunks = document_chunks(document)
    if not chunks:
        return ""
    return join_context(chunks, bm25_ranking(chunks, question), top_k, max_chars)
