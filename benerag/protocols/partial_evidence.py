"""Partial-evidence condition of Table 19: context provenance, substring diagnostic, worst-case bounds (Appendix H.4).

The partial-evidence contexts of Table 19 use the edited document's text as the own-document key, which never
matches the distractor pool, so the question's original document stays eligible as a distractor source (the
construction defect described in Appendix H.4). The replay rebuilds every context from one shared BM25 score vector
under three exclusion rules (``pool_contexts.EXCLUSION_RULES``): ``as_run`` (the contexts of Table 19),
``own_document`` (the original document is excluded) and ``own_and_copies`` (exact copies of the removed paragraph
held by other documents are filtered too). Questions whose context changes under a rule get an unknown retrieval
answer in the worst-case bounds; all other answers are kept.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np
import pandas as pd

from benerag.data.chunking import ChunkingSpec, document_chunks
from benerag.data.distractors import ContextAssembly, DistractorPool, dataset_pool
from benerag.protocols.pool_contexts import (
    DROP_SEED,
    EXCLUSION_RULES,
    POOL_CONTEXT_SPECS,
    EditedDocument,
    PoolContextSpec,
    drop_supporting_paragraph,
    rule_exclusions,
    spec_context,
    supporting_paragraph_indices,
)

FIX_RULES = ("own_document", "own_and_copies")


@dataclass(frozen=True)
class RemovedParagraph:
    """The removed supporting paragraph of one question: its chunk texts and title(s)."""

    chunks: frozenset[str]
    titles: tuple[str, ...]


def removed_paragraph(
    edited: EditedDocument, titles: Sequence[str], own_chunks: list[str], chunking: ChunkingSpec
) -> RemovedParagraph:
    """Chunks of the removed paragraph that do not survive in the edited document, and its title(s)."""
    if edited.dropped is None:
        return RemovedParagraph(frozenset(), ())
    first_hit = {}
    for title in titles:
        hits = supporting_paragraph_indices(edited.paragraphs, [title])
        if hits:
            first_hit[title] = hits[0]
    removed_titles = tuple(t for t in titles if first_hit.get(t) == edited.dropped)
    chunks = set(document_chunks(edited.paragraphs[edited.dropped], chunking)) - set(own_chunks)
    return RemovedParagraph(frozenset(chunks), removed_titles)


def removed_visibility(
    assembly: ContextAssembly, pool: DistractorPool, removed: RemovedParagraph, own_owner: int
) -> dict[str, int]:
    """Visible context chunks that come from the removed paragraph, by owner, and same-title chunks of others."""
    counts = {"removed_own_visible": 0, "removed_other_visible": 0, "same_title_other_visible": 0}
    for j, visible in zip(assembly.top, assembly.visible(), strict=True):
        source = assembly.sources[j]
        if source < 0:
            continue
        own_doc = pool.owners[source] == own_owner
        is_removed = pool.chunks[source] in removed.chunks
        counts["removed_own_visible"] += int(is_removed and own_doc and visible)
        counts["removed_other_visible"] += int(is_removed and not own_doc and visible)
        counts["same_title_other_visible"] += int(
            not own_doc and visible and any(pool.paragraphs[source].startswith(t + ":") for t in removed.titles)
        )
    return counts


class SourceQuestion(Protocol):
    qid: str
    question: str
    source_document: str


def replay_question(
    pool: DistractorPool, row: SourceQuestion, titles: Sequence[str], rng: np.random.Generator, spec: PoolContextSpec
) -> dict[str, object]:
    """Contexts of one question under every exclusion rule and the provenance flags of the as-run context."""
    edited = drop_supporting_paragraph(row.source_document, titles, rng)
    own = document_chunks(edited.edited, spec.chunking)
    original = document_chunks(edited.original, spec.chunking)
    scores = pool.scores(row.question)
    contexts = {}
    assemblies = {}
    for name, rule in EXCLUSION_RULES.items():
        excluded, filtered = rule_exclusions(rule, edited.edited, edited.original, own, original, pool.doc_index)
        assemblies[name] = spec_context(pool, own, row.question, spec, excluded, filtered, pool_scores=scores)
        contexts[name] = assemblies[name].context
    removed = removed_paragraph(edited, titles, own, spec.chunking)
    record = {
        "qid": row.qid,
        "dropped": int(edited.dropped is not None),
        "removed_title": "|".join(removed.titles),
        "context": contexts["as_run"],
    }
    record.update(removed_visibility(assemblies["as_run"], pool, removed, pool.doc_index[edited.original]))
    record.update({f"changed_{name}": int(contexts[name] != contexts["as_run"]) for name in FIX_RULES})
    return record


def replay_partial_evidence(
    questions: pd.DataFrame,
    corpus: pd.DataFrame,
    supporting_titles: Mapping[str, Sequence[str]],
    progress: Callable[[int], None] | None = None,
) -> pd.DataFrame:
    """One row per HotpotQA test question (sorted qid order, the builder's paragraph-drop order)."""
    spec = POOL_CONTEXT_SPECS["partial_evidence"]
    rows = questions[questions["dataset"] == spec.dataset].sort_values("qid").reset_index(drop=True)
    pool = dataset_pool(corpus.loc[corpus["dataset"] == spec.dataset, "source_document"].tolist(), spec.chunking)
    rng = np.random.default_rng(DROP_SEED)
    records = []
    for row in rows.itertuples(index=False):
        records.append(replay_question(pool, row, supporting_titles.get(row.qid, []), rng, spec))
        if progress is not None:
            progress(len(records))
    return pd.DataFrame(records)


def replay_summary(replay: pd.DataFrame, stored_contexts: Mapping[str, str]) -> dict[str, object]:
    """Provenance counts of Appendix H.4 (removed paragraph in final contexts, changed contexts per rule) and the
    number of replayed as-run contexts equal to the generated partial-evidence contexts."""
    own = replay["removed_own_visible"] > 0
    other = replay["removed_other_visible"] > 0
    return {
        "n": int(len(replay)),
        "removed_paragraph_in_final_context": {
            "any": int((own | other).sum()),
            "own_document": int(own.sum()),
            "other_document": int(other.sum()),
        },
        "changed_contexts": {name: int(replay[f"changed_{name}"].sum()) for name in FIX_RULES},
        "as_run_equals_stored": int(
            sum(c == stored_contexts.get(q) for q, c in zip(replay["qid"], replay["context"], strict=True))
        ),
    }


class TitleContainment(TypedDict):
    n: int
    both_n: int
    none_n: int
    both_pct: float
    none_pct: float
    both_qids: list[str]


def title_colon_containment(
    contexts: Mapping[str, str], supporting_titles: Mapping[str, Sequence[str]]
) -> TitleContainment:
    """Title-plus-colon diagnostic of Appendix H.4: contexts containing '<title>:' for both / none of two titles."""
    both_qids, none_n = [], 0
    for qid, context in contexts.items():
        hits = [(t + ":") in context for t in list(supporting_titles.get(qid, []))[:2]]
        if len(hits) == 2 and all(hits):
            both_qids.append(qid)
        none_n += int(not any(hits))
    n = len(contexts)
    return {
        "n": n,
        "both_n": len(both_qids),
        "none_n": none_n,
        "both_pct": round(100 * len(both_qids) / n, 1),
        "none_pct": round(100 * none_n / n, 1),
        "both_qids": both_qids,
    }


ATTRIBUTION_RULES: tuple[tuple[str, Callable[[Mapping[str, int]], bool]], ...] = (
    ("not_removed", lambda r: r["dropped"] == 0),
    ("own_doc_reentry", lambda r: r["removed_own_visible"] > 0),
    ("other_doc_copy", lambda r: r["removed_other_visible"] > 0),
    ("other_doc_sametitle", lambda r: r["same_title_other_visible"] > 0 and r["removed_other_visible"] == 0),
)


def attribute_both(replay: pd.DataFrame, both_qids: Sequence[str]) -> dict[str, object]:
    """Mechanism behind each partial-evidence context that still names both supporting titles (Appendix H.4): the
    first matching rule of ``ATTRIBUTION_RULES``, else a string-only match."""
    by_qid = replay.set_index("qid")
    primary = pd.Series(
        [next((name for name, rule in ATTRIBUTION_RULES if rule(by_qid.loc[qid])), "string_only") for qid in both_qids],
        dtype=object,
    )
    return {"n_both": len(primary), "primary_counts": {k: int(v) for k, v in primary.value_counts().items()}}


class GapBounds(TypedDict):
    n: int
    n_changed: int
    gap_interval: list[float]


def worst_case_gap_bounds(
    decisions: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray, changed: np.ndarray
) -> GapBounds:
    """Analytical worst-case F1-gap bounds of Appendix H.4: range of mean(served - RAG) when changed contexts may
    have any retrieval F1 in [0, 1].

    Retrieved questions cancel (the unknown answer enters both policies); a skipped changed question contributes
    llm_f1 - x with x in [0, 1].
    """
    use, changed = np.asarray(decisions, bool), np.asarray(changed, bool)
    llm, rag = np.asarray(llm_f1, float), np.asarray(rag_f1, float)
    n = len(use)
    keep, skip = ~changed, ~use
    gap_keep = float((llm - rag)[keep & skip].sum())
    changed_skipped = changed & skip
    return {
        "n": n,
        "n_changed": int(changed.sum()),
        "gap_interval": [
            (gap_keep + float((llm[changed_skipped] - 1.0).sum())) / n,
            (gap_keep + float(llm[changed_skipped].sum())) / n,
        ],
    }
