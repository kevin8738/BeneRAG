"""Appendix H.7 and Table 2: router frames of the dataset-transfer sets from the merged source-generator outputs.

Per dataset: ``<name>_assembled.csv`` (the frame builder's input) and ``frame.parquet`` (the router frame); every
row is an evaluation row of the frozen-router transfer.

Inputs: data/transfer/<name>/questions.parquet, data/transfer/suite/<name>/{llm,conf,rag}.jsonl.
Outputs: data/transfer/suite/<name>/<name>_assembled.csv and frame.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.data.suite import SUITE_DATASETS, assemble_suite_table, build_suite_frame
from benerag.io import iter_jsonl, write_table
from benerag.paths import suite_dir, transfer_set_dir


def by_qid(path: Path) -> dict[str, dict]:
    return {str(r["qid"]): r for r in iter_jsonl(path)}


def build(name: str, source_dir: Path, work_dir: Path) -> pd.DataFrame:
    questions = pd.read_parquet(source_dir / "questions.parquet").reset_index(drop=True)
    llm, conf, rag = (by_qid(work_dir / f"{job}.jsonl") for job in ("llm", "conf", "rag"))
    assembled = assemble_suite_table(questions, llm, conf, rag)
    csv_path = write_table(work_dir / f"{name}_assembled.csv", assembled)
    frame = build_suite_frame(csv_path, questions)
    write_table(work_dir / "frame.parquet", frame)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(SUITE_DATASETS))
    args = parser.parse_args()
    for name in args.datasets.split(","):
        frame = build(name, transfer_set_dir(name), suite_dir(name))
        print(name, len(frame), f"Always LLM {frame.llm_f1.mean():.4f}", f"Always RAG {frame.rag_f1.mean():.4f}")


if __name__ == "__main__":
    main()
