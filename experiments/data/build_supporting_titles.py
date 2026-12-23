"""Appendix H.4 and Table 19: supporting-paragraph titles of the HotpotQA canonical test questions.

The partial-evidence condition removes one of the two supporting paragraphs of a HotpotQA question; its titles are the
distinct titles of the question's supporting facts in HotpotQA (distractor setting), sorted.

Inputs: Hugging Face hotpotqa/hotpot_qa (pinned Hub commit), the canonical split.
Outputs: data/corpus/hotpot_supporting_titles.json (qid -> titles, 4,185 questions in corpus order).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benerag.data.source_datasets import hf_loader, hotpot_supporting_titles
from benerag.paths import canonical_split_path, supporting_titles_path
from benerag.router.frame import read_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--cache-dir", help="datasets cache directory")
    parser.add_argument("--out", type=Path, default=supporting_titles_path())
    args = parser.parse_args()
    qids = [q for q, s in read_split(args.split).items() if s == "test"]
    titles = hotpot_supporting_titles(hf_loader(args.cache_dir), qids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(titles), encoding="utf-8")
    print(f"{len(titles)} questions -> {args.out}")


if __name__ == "__main__":
    main()
