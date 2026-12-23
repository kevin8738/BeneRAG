"""Protocols of Appendices B.2, G.4 and H.3-H.8: assemble the RAG inputs (question + protocol context) (CPU).

Inputs:  --corpus base corpus; --split canonical split; protocol context JSONL files (jsonl protocols);
         --shared-corpus-dir shared-corpus retrieval and context budget (shared_corpus)
Outputs: --out protocols/<name>/inputs.parquet and inputs_manifest.json

Example:
  python experiments/protocols/prepare_rag_inputs.py --protocol shared_corpus
"""

from __future__ import annotations

import argparse

from benerag.paths import (
    canonical_split_path,
    protocol_context_path,
    protocol_inputs_path,
    shared_corpus_dir,
    source_questions_path,
)
from benerag.protocols.inputs import ContextSources, protocol_inputs, read_corpus, write_inputs
from benerag.protocols.registry import PROTOCOLS, get_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    parser.add_argument("--corpus", default=str(source_questions_path()))
    parser.add_argument("--split", default=str(canonical_split_path()))
    parser.add_argument("--shared-corpus-dir", default=str(shared_corpus_dir()))
    parser.add_argument("--out", default=None, help="inputs parquet (default protocols/<name>/inputs.parquet)")
    args = parser.parse_args()

    protocol = get_protocol(args.protocol)
    sources = ContextSources(
        corpus=read_corpus(args.corpus, args.split),
        context_path=protocol_context_path,
        shared_corpus_dir=args.shared_corpus_dir,
    )
    inputs = protocol_inputs(protocol, sources)
    out = write_inputs(args.out or protocol_inputs_path(protocol.name), inputs, protocol)
    print(f"{protocol.name}: {len(inputs)} inputs -> {out}")


if __name__ == "__main__":
    main()
