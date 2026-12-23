"""RAG inputs of a protocol, one row per (question, context) in generation chunks (Appendices B.2, H.3-H.5 and H.8).

Retrieval does not depend on the generator: every protocol context comes from the retrieval outputs of the data
steps (pool-context variants, BGE pools, shared-corpus retrieval) or is recomputed from the question's own source
document (distractor-free contexts); only the question strings come from the source corpus, so the RAG prompt
differs from the canonical one only in its context. ``CONTEXT_SOURCES`` maps a protocol's ``context`` kind to the
function that returns its ``(config, {qid: context})`` groups.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from benerag.data.chunking import own_document_context
from benerag.data.shared_corpus import BUDGET_TOKENIZER, BUDGET_TOKENIZER_REVISION, BUDGET_TOP_K, budget_context
from benerag.generation.settings import CHUNK_ROWS
from benerag.io import iter_jsonl, read_json, sha256_file, write_json, write_table
from benerag.protocols.registry import RetrievalProtocol


def read_corpus(path: str | Path, split_path: str | Path) -> pd.DataFrame:
    """Source-corpus rows of the canonical split (qid, dataset, question, gold_answers, source_document, split).

    Cells are read with pandas' default missing-value parsing, as the generation corpus was, so a question string
    is ``str()`` of the parsed cell.
    """
    corpus = pd.read_csv(path, usecols=pd.Index(["qid", "dataset", "question", "gold_answers", "source_document"]))
    corpus["qid"] = corpus["qid"].astype(str)
    split = pd.read_csv(split_path, dtype=str)
    corpus = corpus[corpus["qid"].isin(set(split["qid"]))].reset_index(drop=True)
    corpus["split"] = corpus["qid"].map(dict(zip(split["qid"], split["split"], strict=True)))
    if not corpus["qid"].is_unique or len(corpus) != len(split):
        raise ValueError("the corpus does not cover the canonical split exactly once")
    return corpus


def read_contexts(path: str | Path) -> dict[str, str]:
    """``qid -> context`` from a JSONL file with ``qid`` and ``context`` (duplicate qids are an error)."""
    contexts: dict[str, str] = {}
    for record in iter_jsonl(path):
        qid = str(record["qid"])
        if qid in contexts:
            raise ValueError(f"{path}: duplicate qid {qid}")
        contexts[qid] = record["context"]
    return contexts


def clean_context(document: object, question: object) -> str:
    """Distractor-free context (Appendix H.5): BM25 top-3 of the question's own-document chunks, cut at 700 characters."""
    return own_document_context(document, question)


def load_budget_tokenizer() -> object:
    """Tokenizer of the shared-corpus token budget: Qwen2.5-7B-Instruct at its pinned Hub commit (Appendix H.3)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BUDGET_TOKENIZER, revision=BUDGET_TOKENIZER_REVISION, use_fast=True)


def shared_corpus_contexts(directory: str | Path, tokenizer: object) -> dict[str, str]:
    """Top-3 retrieved SQuAD passages of every shared-corpus question cut at the chosen token budget (Appendix H.3)."""
    directory = Path(directory)
    budget = read_json(directory / "context_budget_passage.json")["chosen_budget"]
    questions = pd.read_parquet(directory / "squad_questions_passage.parquet")
    retrieval = pd.read_parquet(directory / "retrieval_passage.parquet")
    rows = questions.merge(retrieval[["qid", "passage_ids"]], on="qid", validate="one_to_one")
    passages = pd.read_parquet(directory / "corpus_units_passage.parquet")["text"].to_numpy()
    contexts = {}
    for qid, passage_ids in zip(rows["qid"], rows["passage_ids"], strict=True):
        selected = passages[list(passage_ids[:BUDGET_TOP_K])].tolist()
        contexts[str(qid)] = budget_context(selected, tokenizer, budget)[0]
    return contexts


@dataclass
class ContextSources:
    """Where the context sources of the protocols live."""

    corpus: pd.DataFrame
    context_path: Callable[[str], Path]
    shared_corpus_dir: Path | None = None
    tokenizer_loader: Callable[[], object] = load_budget_tokenizer


ContextGroups = list[tuple[str | None, dict[str, str]]]


def _jsonl_groups(protocol: RetrievalProtocol, sources: ContextSources) -> ContextGroups:
    files = [read_contexts(sources.context_path(name)) for name in protocol.context_files]
    if protocol.configs:
        return list(zip(protocol.configs, files, strict=True))
    merged: dict[str, str] = {}
    for contexts in files:
        if set(contexts) & set(merged):
            raise ValueError(f"{protocol.name}: context files overlap")
        merged.update(contexts)
    return [(None, merged)]


def _clean_groups(protocol: RetrievalProtocol, sources: ContextSources) -> ContextGroups:
    corpus = sources.corpus
    rows = zip(corpus["qid"], corpus["source_document"], corpus["question"], strict=True)
    return [(None, {q: clean_context(document, question) for q, document, question in rows})]


def _shared_corpus_groups(protocol: RetrievalProtocol, sources: ContextSources) -> ContextGroups:
    if sources.shared_corpus_dir is None:
        raise ValueError("the shared-corpus protocol needs the shared-corpus directory")
    return [(None, shared_corpus_contexts(sources.shared_corpus_dir, sources.tokenizer_loader()))]


CONTEXT_SOURCES: dict[str, Callable[[RetrievalProtocol, ContextSources], ContextGroups]] = {
    "jsonl": _jsonl_groups,
    "clean_chunks": _clean_groups,
    "shared_corpus": _shared_corpus_groups,
}


def inputs_for_contexts(corpus: pd.DataFrame, contexts: Mapping[str, str], config: str | None = None) -> pd.DataFrame:
    """Input rows of the corpus questions that have a context, in corpus order (key ``<config>:<qid>``)."""
    rows = corpus[corpus["qid"].isin(set(contexts))]
    if len(rows) != len(contexts):
        raise ValueError(f"{len(contexts) - len(rows)} context qids are outside the corpus split")
    qids = rows["qid"].to_numpy()
    table = pd.DataFrame(
        {
            "key": qids if config is None else [f"{config}:{q}" for q in qids],
            "qid": qids,
            "question": [str(q) for q in rows["question"]],
            "context": [contexts[q] for q in qids],
            "split": rows["split"].to_numpy(),
            "dataset": rows["dataset"].to_numpy(),
        }
    )
    if config is not None:
        table["config"] = config
    return table


def protocol_inputs(protocol: RetrievalProtocol, sources: ContextSources) -> pd.DataFrame:
    """RAG input table of a generated protocol (configurations stacked in registry order)."""
    groups = CONTEXT_SOURCES[protocol.context](protocol, sources)
    table = pd.concat([inputs_for_contexts(sources.corpus, ctx, cfg) for cfg, ctx in groups], ignore_index=True)
    if len(table) != protocol.n_questions or not table["key"].is_unique:
        raise ValueError(f"{protocol.name}: {len(table)} input rows, expected {protocol.n_questions} unique keys")
    return table


def n_chunks(n_rows: int, chunk_rows: int = CHUNK_ROWS) -> int:
    """Number of generation chunks of an input table."""
    return (n_rows + chunk_rows - 1) // chunk_rows


def chunk_rows(inputs: pd.DataFrame, chunk: int, chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """Rows of one generation chunk (``chunk_rows`` consecutive input rows)."""
    return inputs.iloc[chunk * chunk_rows : (chunk + 1) * chunk_rows].reset_index(drop=True)


def write_inputs(path: str | Path, inputs: pd.DataFrame, protocol: RetrievalProtocol) -> Path:
    """Write the input table and a manifest (row counts, chunking, context lengths, input hash)."""
    path = write_table(path, inputs)
    manifest = {
        "protocol": protocol.name,
        "description": protocol.description,
        "n": len(inputs),
        "chunk_rows": CHUNK_ROWS,
        "n_chunks": n_chunks(len(inputs)),
        "splits": inputs["split"].value_counts().to_dict(),
        "datasets": inputs["dataset"].value_counts().to_dict(),
        "context_chars": inputs["context"].str.len().describe().round(1).to_dict(),
        "empty_contexts": int((inputs["context"] == "").sum()),
        "inputs_sha256": sha256_file(path),
    }
    write_json(Path(path).with_name("inputs_manifest.json"), manifest)
    return path
