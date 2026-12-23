"""Appendix H.7: source-generator inputs (qid, question, context) of the TriviaQA, NQ and MuSiQue-Ans transfer sets.

Inputs: data/transfer/<name>/questions.parquet and contexts.jsonl (experiments/data/build_transfer_set.py).
Outputs: data/transfer/suite/<name>/inputs.parquet and inputs_manifest.json (generation chunks, input hashes).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.data.suite import SUITE_DATASETS, chunk_bounds, suite_inputs
from benerag.io import iter_jsonl, sha256_file, write_json, write_table
from benerag.paths import suite_dir, transfer_set_dir


def build(name: str, source_dir: Path, out_dir: Path) -> None:
    questions = pd.read_parquet(source_dir / "questions.parquet").reset_index(drop=True)
    if len(questions) != SUITE_DATASETS[name]:
        raise ValueError(f"{name}: {len(questions)} questions, expected {SUITE_DATASETS[name]}")
    contexts = {r["qid"]: r["context"] for r in iter_jsonl(source_dir / "contexts.jsonl")}
    path = write_table(out_dir / "inputs.parquet", suite_inputs(questions, contexts))
    write_json(
        out_dir / "inputs_manifest.json",
        {
            "dataset": name,
            "n": len(questions),
            "chunks": chunk_bounds(len(questions)),
            "source_sha256": {f: sha256_file(source_dir / f) for f in ("questions.parquet", "contexts.jsonl")},
            "inputs_sha256": sha256_file(path),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(SUITE_DATASETS))
    args = parser.parse_args()
    for name in args.datasets.split(","):
        build(name, transfer_set_dir(name), suite_dir(name))


if __name__ == "__main__":
    main()
