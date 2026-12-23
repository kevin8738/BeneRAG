"""Section 4.4, Table 4 and Appendix H.1: question sets and generator inputs of the open-weight target generators.

``test`` is every canonical test question; ``train_10k`` and ``val_2k`` are seed-42 draws from the canonical train
and validation questions (``benerag.data.target_inputs``).

Inputs: the canonical split, data/corpus/source_questions.csv, data/contexts/distractor_contexts_dist5.jsonl.
Outputs: data/targets/qid_sets.json and data/targets/inputs.jsonl (qid, set, dataset, question, context).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benerag.data.corpus import read_source_questions
from benerag.data.target_inputs import DRAWN_SETS, SET_SEED, input_rows, question_sets
from benerag.io import iter_jsonl, sha256_file, write_jsonl
from benerag.paths import canonical_split_path, distractor_contexts_path, source_questions_path, targets_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    parser.add_argument("--out-dir", type=Path, default=targets_dir())
    args = parser.parse_args()
    split = pd.read_csv(args.split, dtype=str)
    sets = question_sets(split)
    meta = {
        "method": f"test = canonical test qids in split-file order; {', '.join(DRAWN_SETS)} = "
        f"default_rng({SET_SEED}).choice without replacement over the split's qids, drawn order",
        "canonical_split_sha256": sha256_file(args.split),
        "sizes": {k: len(v) for k, v in sets.items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "qid_sets.json").write_text(json.dumps({"meta": meta, **sets}, indent=1) + "\n", encoding="utf-8")
    corpus = read_source_questions(args.corpus, ["qid", "dataset", "question"])
    contexts = {str(r["qid"]): r.get("context", "") for r in iter_jsonl(args.contexts)}
    write_jsonl(args.out_dir / "inputs.jsonl", input_rows(sets, corpus, contexts))


if __name__ == "__main__":
    main()
