"""Protocols of Appendices B.2, G.4 and H.3-H.8: generate the Qwen3.5-9B retrieval answers of a protocol (GPU).

Chunks of 2,500 inputs are written to protocols/<name>/parts/; running the command again resumes. ``--chunks``
splits the work across several processes (e.g. 0:40 and 40:78 on two GPUs with different ``--worker`` tags).

Inputs:  --inputs protocols/<name>/inputs.parquet of prepare_rag_inputs.py
Outputs: --parts-dir rag_c<chunk>_<worker>.jsonl, done_c<chunk>_<worker>.json, generation_settings_<worker>.json

Examples:
  python experiments/protocols/generate_rag_answers.py --protocol clean --device cuda:0 --batch-size 16
  python experiments/protocols/generate_rag_answers.py --protocol clean --dry-prompts 2      # print prompts only
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from benerag.io import read_table, write_json
from benerag.paths import protocol_inputs_path, protocol_parts_dir
from benerag.protocols.generation import (
    build_prompt,
    decoding_kwargs,
    generate_protocol,
    generation_settings,
    load_model,
    load_tokenizer,
)
from benerag.protocols.inputs import n_chunks
from benerag.protocols.registry import PROTOCOLS, get_protocol


def chunk_range(text: str | None, total: int) -> range:
    """``START:END`` (end exclusive) or all chunks."""
    if not text:
        return range(total)
    start, end = (int(v) for v in text.split(":"))
    if not 0 <= start < end <= total:
        raise SystemExit(f"--chunks must satisfy 0 <= START < END <= {total}")
    return range(start, end)


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    parser.add_argument("--inputs", default=None, help="inputs parquet (default protocols/<name>/inputs.parquet)")
    parser.add_argument("--parts-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="default: the protocol's reference batch size (the batch size of the paper's answers)")
    parser.add_argument("--worker", default="local", help="tag in the part file names")
    parser.add_argument("--chunks", default=None, help="START:END chunk range")
    parser.add_argument("--dry-prompts", type=int, default=0, help="print the first N prompts and exit (no GPU)")
    args = parser.parse_args()

    protocol = get_protocol(args.protocol)
    inputs = read_table(args.inputs or protocol_inputs_path(protocol.name))
    tokenizer = load_tokenizer()
    if args.dry_prompts:
        for row in inputs.head(args.dry_prompts).itertuples(index=False):
            print(repr(build_prompt(tokenizer, row.question, row.context)))
        print(decoding_kwargs(tokenizer)[1])
        return

    batch_size = args.batch_size or protocol.reference_batch_size
    out_dir = Path(args.parts_dir) if args.parts_dir else protocol_parts_dir(protocol.name)
    model = load_model(args.device)
    write_json(out_dir / f"generation_settings_{args.worker}.json",
               generation_settings(tokenizer, batch_size, args.device))
    generate_protocol(inputs, out_dir, tokenizer, model, batch_size, args.worker,
                      chunk_range(args.chunks, n_chunks(len(inputs))))


if __name__ == "__main__":
    main()
