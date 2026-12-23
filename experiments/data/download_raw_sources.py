"""Appendix H.7: download the raw Natural Questions and MuSiQue-Ans files of the dataset-transfer sets.

``nq``       the seven Natural Questions dev/validation shards of the pinned Hub commit (1.34 GB);
``musique``  ``musique_ans_v1.0_dev.jsonl`` from the official MuSiQue v1.0 data archive (272 MB download).
Every file is checked against its pinned SHA-256; files already present with the right digest are kept. TriviaQA is
read through ``datasets`` by ``experiments/data/build_transfer_set.py``.

Inputs: none (network).
Outputs: data/raw/natural_questions/dev/validation-*.parquet, data/raw/musique/musique_ans_v1.0_dev.jsonl.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.raw_sources import DOWNLOADS
from benerag.paths import raw_sources_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DOWNLOADS), help="comma-separated subset of nq, musique")
    parser.add_argument("--out-dir", type=Path, default=raw_sources_dir())
    args = parser.parse_args()
    for name in args.datasets.split(","):
        print(f"{name}: {DOWNLOADS[name](args.out_dir)}")


if __name__ == "__main__":
    main()
