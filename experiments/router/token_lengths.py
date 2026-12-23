"""Appendix D.1 (correctness routers across comparisons): encoder token length of every serialized router input.

BeneRAG, unweighted F-B and the common F-C read the same serialized text column of the router frame; each text is
tokenized with the router tokenizer (DeBERTa-v3-base, as in training, special tokens included, no truncation) and
compared with the 256-token limit of Appendix C.1. On the canonical frame none of the 193,216 texts exceeds it.

Reads:  a router frame (--frame, default the canonical K = 3 frame).
Writes: --out JSON (default outputs/router/token_lengths.json): number of texts, longest text and number of texts
        over the limit, overall and per split.

Example:
    python experiments/router/token_lengths.py
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping

import numpy as np

from benerag.io import read_table, sha256_file, write_json
from benerag.paths import canonical_frame_path, output_path
from benerag.router.model import ENCODER_NAME, load_tokenizer, token_lengths
from benerag.router.serialize import MAX_TOKENS


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--out", default=str(output_path("router", "token_lengths.json")))
    return ap.parse_args()


def length_counts(lengths: np.ndarray, max_len: int = MAX_TOKENS) -> Mapping[str, int]:
    """Number of texts, the longest text and the number of texts over ``max_len`` tokens."""
    return {
        "n_texts": int(len(lengths)),
        "max_tokens": int(lengths.max()),
        "n_over_limit": int((lengths > max_len).sum()),
    }


def main() -> None:
    args = parse_args()
    frame = read_table(args.frame, columns=["qid", "split", "text"])
    lengths = token_lengths(load_tokenizer(ENCODER_NAME), frame["text"].tolist())
    splits = frame["split"].to_numpy()
    report = {
        "frame": str(args.frame),
        "frame_sha256": sha256_file(args.frame),
        "encoder": ENCODER_NAME,
        "max_len": MAX_TOKENS,
        **length_counts(lengths),
        "by_split": {s: length_counts(lengths[splits == s]) for s in frame["split"].unique()},
    }
    write_json(args.out, report)
    print(
        f"{report['n_texts']} texts, longest {report['max_tokens']} tokens, {report['n_over_limit']} over "
        f"{MAX_TOKENS} -> {args.out}"
    )


if __name__ == "__main__":
    main()
