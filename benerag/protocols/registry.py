"""Registry of the retrieval protocols of the paper (Appendices B.2, G.4 and H.3-H.8; Section 4.4).

A protocol fixes how the retrieval context of each question is built. ``context`` names the context source used by
``benerag.protocols.inputs`` to assemble the RAG inputs:

  clean_chunks   the source document's own top-3 chunks without distractors, joined and cut at 700 characters
                 (the distractor-free condition of Appendix H.5)
  jsonl          one or more ``qid -> context`` JSONL files (``context_files``), e.g. built by
                 ``benerag.protocols.pool_contexts`` or by the BGE pool miner (Appendix H.8)
  shared_corpus  top-3 passages of the shared SQuAD BM25 index, packed to the 768-token budget of Appendix H.3
                 (counted with the Qwen2.5 tokenizer)

Protocols whose answers cover train and validation questions (``retrainable``) also get a protocol router frame, so
routers can be retrained and thresholds recalibrated on protocol labels; the others only have test answers and are
evaluated with frozen routers. The comment above each entry names the paper objects it feeds.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalProtocol:
    """One retrieval protocol: how its contexts are built and how many RAG inputs it has.

    ``reference_batch_size`` is the generation batch size of the answers behind the paper's tables (greedy fp16
    outputs can depend on the batch composition).
    """

    name: str
    description: str
    context: str
    n_questions: int
    retrainable: bool
    reference_batch_size: int
    context_files: tuple[str, ...] = ()
    configs: tuple[str, ...] = ()


RETRIEVAL_SENSITIVITY_CONFIGS = ("w280", "w560", "k1", "k5", "c500", "c1000")

_PROTOCOLS = (
    # Table 21, Table 20 1:0 row, Appendix H.5 text, Section 4.4 distractor-free sentence.
    RetrievalProtocol(
        name="clean",
        description="Distractor-free: the source document's own top-3 chunks, 700 characters",
        context="clean_chunks",
        n_questions=193_216,
        retrainable=True,
        reference_batch_size=16,
    ),
    # Table 20 1:1 row.
    RetrievalProtocol(
        name="ratio_1to1",
        description="Query-specific pools with 1:1 BM25 distractors, BM25 top-3, 700 characters",
        context="jsonl",
        n_questions=10_000,
        retrainable=False,
        reference_batch_size=48,
        context_files=("ratio_1to1",),
    ),
    # Table 20 1:2 row.
    RetrievalProtocol(
        name="ratio_1to2",
        description="Query-specific pools with 1:2 BM25 distractors, BM25 top-3, 700 characters",
        context="jsonl",
        n_questions=10_000,
        retrainable=False,
        reference_batch_size=48,
        context_files=("ratio_1to2",),
    ),
    # Table 19 2,000-character row.
    RetrievalProtocol(
        name="context_2000",
        description="Canonical 1:5 pools with the context cut at 2,000 instead of 700 characters",
        context="jsonl",
        n_questions=10_000,
        retrainable=False,
        reference_batch_size=48,
        context_files=("context_2000",),
    ),
    # Table 19 partial-evidence row, Appendix H.4 text.
    RetrievalProtocol(
        name="partial_evidence",
        description="HotpotQA with one supporting paragraph removed from the source document (contexts as run)",
        context="jsonl",
        n_questions=4_185,
        retrainable=False,
        reference_batch_size=48,
        context_files=("partial_evidence",),
    ),
    # Table 6, Appendix B.2 text.
    RetrievalProtocol(
        name="retrieval_sensitivity",
        description="Chunk window, top-k and context-length variants of the canonical pools (one input file)",
        context="jsonl",
        n_questions=60_000,
        retrainable=False,
        reference_batch_size=48,
        context_files=tuple(f"retrieval_sensitivity_{c}" for c in RETRIEVAL_SENSITIVITY_CONFIGS),
        configs=RETRIEVAL_SENSITIVITY_CONFIGS,
    ),
    # Table 3, Appendix H.3, Table G.1, Appendix G.4 text, Section 4.4 shared-corpus paragraphs and five-seed
    # sentence. Appendix H.3: the 768-token shared-corpus context budget is counted with the Qwen2.5 tokenizer.
    RetrievalProtocol(
        name="shared_corpus",
        description="SQuAD questions against one shared BM25 passage index (20,879 passages), top-3 passages "
        "cut at 768 Qwen2.5 tokens",
        context="shared_corpus",
        n_questions=82_759,
        retrainable=True,
        reference_batch_size=16,
    ),
    # Tables H.4 and H.5, Appendix H.8 text, Section 4.4 BGE paragraph.
    RetrievalProtocol(
        name="bge_pool",
        description="BGE-mined candidate pools with BGE top-3 ranking, 700 characters",
        context="jsonl",
        n_questions=193_216,
        retrainable=True,
        reference_batch_size=16,
        context_files=("bge_pool_trainval", "bge_pool_test"),
    ),
)

PROTOCOLS: dict[str, RetrievalProtocol] = {p.name: p for p in _PROTOCOLS}


def get_protocol(name: str) -> RetrievalProtocol:
    """The registered protocol called ``name``."""
    if name not in PROTOCOLS:
        raise KeyError(f"unknown protocol {name!r}; registered: {', '.join(PROTOCOLS)}")
    return PROTOCOLS[name]
