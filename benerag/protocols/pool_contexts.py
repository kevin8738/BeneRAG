"""Variants of the query-specific distractor contexts (Appendix B.1 recipe; Tables 6, 19 and 20).

The pools and contexts are built by ``benerag.data.distractors`` (the canonical recipe of Appendix B.1); a variant
changes the chunking window and stride, the distractor ratio, the number of chunks kept or the character cut,
restricts the questions to one dataset, or first removes one supporting paragraph from each HotpotQA document
(partial evidence, Appendix H.4).

``POOL_CONTEXT_SPECS`` registers the variants of the paper: distractor ratio (Table 20), 2,000-character context,
partial evidence and its HotpotQA canonical counterpart (Table 19, Appendix H.4), window / top-k / length
sensitivity (Table 6). ``EXCLUSION_RULES`` describes how the question's own document is excluded from the
candidates; the builder uses ``as_run``, which looks the edited text up and therefore excludes nothing for an edited
document, as in the partial-evidence contexts of Table 19. The other two rules are the corrections replayed in
Appendix H.4 (``benerag.protocols.partial_evidence``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from benerag.data.chunking import CONTEXT_CHARS, TOP_K, ChunkingSpec, document_chunks
from benerag.data.distractors import (
    DISTRACTORS_PER_OWN_CHUNK,
    NO_DOCUMENT,
    ContextAssembly,
    DistractorPool,
    assemble_context,
    dataset_pool,
)

DROP_SEED = 42


@dataclass(frozen=True)
class ExclusionRule:
    """Which document text identifies the question's own document and which own chunks are filtered."""

    owner_key: str
    filter_chunks: str


EXCLUSION_RULES: dict[str, ExclusionRule] = {
    "as_run": ExclusionRule(owner_key="document", filter_chunks="document"),
    "own_document": ExclusionRule(owner_key="original_document", filter_chunks="document"),
    "own_and_copies": ExclusionRule(owner_key="original_document", filter_chunks="original_document"),
}


@dataclass(frozen=True)
class PoolContextSpec:
    """One context recipe over query-specific distractor pools."""

    chunking: ChunkingSpec = field(default_factory=ChunkingSpec)
    distractor_ratio: int = DISTRACTORS_PER_OWN_CHUNK
    top_k: int = TOP_K
    max_chars: int = CONTEXT_CHARS
    dataset: str | None = None
    drop_supporting_paragraph: bool = False


POOL_CONTEXT_SPECS: dict[str, PoolContextSpec] = {
    "ratio_1to1": PoolContextSpec(distractor_ratio=1),
    "ratio_1to2": PoolContextSpec(distractor_ratio=2),
    "context_2000": PoolContextSpec(max_chars=2000),
    "partial_evidence": PoolContextSpec(dataset="hotpot_qa", drop_supporting_paragraph=True),
    "hotpot_canonical": PoolContextSpec(dataset="hotpot_qa"),
    "retrieval_sensitivity_w280": PoolContextSpec(chunking=ChunkingSpec(window=280, stride=180)),
    "retrieval_sensitivity_w560": PoolContextSpec(chunking=ChunkingSpec(window=560, stride=380)),
    "retrieval_sensitivity_k1": PoolContextSpec(top_k=1),
    "retrieval_sensitivity_k5": PoolContextSpec(top_k=5),
    "retrieval_sensitivity_c500": PoolContextSpec(max_chars=500),
    "retrieval_sensitivity_c1000": PoolContextSpec(max_chars=1000),
}


def spec_context(
    pool: DistractorPool,
    own_chunks: list[str],
    question: object,
    spec: PoolContextSpec,
    excluded_owner: int,
    filtered: set[str] | None = None,
    pool_scores: np.ndarray | None = None,
) -> ContextAssembly:
    """Candidate pool and context of one question under a variant's ratio, top-k and character cut."""
    return assemble_context(
        pool,
        own_chunks,
        question,
        excluded_owner,
        filtered,
        pool_scores,
        ratio=spec.distractor_ratio,
        top_k=spec.top_k,
        max_chars=spec.max_chars,
    )


def supporting_paragraph_indices(paragraphs: Sequence[str], titles: Sequence[str]) -> list[int]:
    """Sorted indices of the first paragraph starting with ``<title>:`` for each supporting title."""
    found = []
    for title in titles:
        hits = [i for i, p in enumerate(paragraphs) if p.startswith(title + ":")]
        if hits:
            found.append(hits[0])
    return sorted(set(found))


@dataclass(frozen=True)
class EditedDocument:
    """A document with one supporting paragraph removed (``dropped`` is None when no title was found)."""

    original: str
    edited: str
    paragraphs: tuple[str, ...]
    dropped: int | None


def drop_supporting_paragraph(document: object, titles: Sequence[str], rng: np.random.Generator) -> EditedDocument:
    """Remove one supporting paragraph (Appendix H.4): a seeded choice between two found titles, else the only one."""
    original = document if isinstance(document, str) else str(document)
    paragraphs = [p for p in str(document).split("\n\n") if p.strip()]
    found = supporting_paragraph_indices(paragraphs, titles)
    dropped = found[int(rng.integers(len(found)))] if len(found) >= 2 else (found[0] if found else None)
    edited = "\n\n".join(p for i, p in enumerate(paragraphs) if i != dropped)
    return EditedDocument(original=original, edited=edited, paragraphs=tuple(paragraphs), dropped=dropped)


def question_rows(
    source: pd.DataFrame, spec: PoolContextSpec, supporting_titles: Mapping[str, Sequence[str]] | None = None
) -> pd.DataFrame:
    """Questions of a spec (columns qid, dataset, question, document, original_document), in builder order."""
    rows = source[["qid", "dataset", "question", "source_document"]].copy()
    if spec.dataset is not None:
        rows = rows[rows["dataset"] == spec.dataset].sort_values("qid").reset_index(drop=True)
    rows["original_document"] = rows["source_document"]
    if spec.drop_supporting_paragraph:
        if supporting_titles is None:
            raise ValueError("the partial-evidence spec needs the supporting titles")
        rng = np.random.default_rng(DROP_SEED)
        rows["source_document"] = [
            drop_supporting_paragraph(d, supporting_titles.get(q, []), rng).edited
            for q, d in zip(rows["qid"], rows["original_document"], strict=True)
        ]
    return rows.rename(columns={"source_document": "document"})


def build_pool_contexts(
    questions: pd.DataFrame,
    corpus: pd.DataFrame,
    spec: PoolContextSpec,
    supporting_titles: Mapping[str, Sequence[str]] | None = None,
    progress: Callable[[str, int], None] | None = None,
) -> list[dict[str, str]]:
    """``{qid, context}`` records of a spec, dataset by dataset (sorted names), questions in table order.

    ``questions`` has columns qid, dataset, question, source_document; ``corpus`` supplies the documents each
    dataset's distractor pool is sampled from (columns dataset, source_document).
    """
    rule = EXCLUSION_RULES["as_run"]
    rows = question_rows(questions, spec, supporting_titles)
    records = []
    for dataset, group in rows.groupby("dataset"):
        pool = dataset_pool(corpus.loc[corpus["dataset"] == dataset, "source_document"].tolist(), spec.chunking)
        for qid, question, document, original in zip(
            group["qid"], group["question"], group["document"], group["original_document"], strict=True
        ):
            context = _row_context(pool, question, document, original, spec, rule)
            records.append({"qid": qid, "context": context})
            if progress is not None:
                progress(str(dataset), len(records))
    return records


def rule_exclusions(
    rule: ExclusionRule,
    document: str,
    original_document: str,
    own_chunks: list[str],
    original_chunks: list[str],
    doc_index: Mapping[str, int],
) -> tuple[int, set[str]]:
    """Excluded pool owner and filtered chunk texts of an exclusion rule."""
    texts = {"document": (document, own_chunks), "original_document": (original_document, original_chunks)}
    return doc_index.get(texts[rule.owner_key][0], NO_DOCUMENT), set(texts[rule.filter_chunks][1])


def _row_context(
    pool: DistractorPool,
    question: object,
    document: str,
    original_document: str,
    spec: PoolContextSpec,
    rule: ExclusionRule,
) -> str:
    own = document_chunks(document, spec.chunking)
    if not own:
        return ""
    original = own if original_document == document else document_chunks(original_document, spec.chunking)
    excluded, filtered = rule_exclusions(rule, document, original_document, own, original, pool.doc_index)
    return spec_context(pool, own, question, spec, excluded, filtered=filtered).context
