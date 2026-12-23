"""Appendix H.7 and Table 2: a dataset-transfer question set and its canonical 1:5 distractor contexts.

``triviaqa`` reads the rc.wikipedia validation split through ``datasets`` (default all 7,993 questions; ``--n 2000``
gives the development subset); ``nq`` reads the Natural Questions validation shards (all 3,610 eligible questions);
``musique`` reads ``musique_ans_v1.0_dev.jsonl`` (all 2,417 questions). The NQ and MuSiQue files are written by
``experiments/data/download_raw_sources.py`` and checked against their SHA-256 before reading.

Inputs: Hugging Face TriviaQA, or data/raw/natural_questions/dev/*.parquet, or data/raw/musique/*.jsonl.
Outputs: data/transfer/<dataset>[_<n>]/questions.parquet, contexts.jsonl and build_audit.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data import natural_questions as nq
from benerag.data import transfer_sets as ts
from benerag.data.raw_sources import MUSIQUE_DIR, NQ_DIR, check_digest
from benerag.io import write_json, write_jsonl, write_table
from benerag.paths import raw_sources_dir, transfer_set_dir


def triviaqa(args: argparse.Namespace) -> tuple:
    data = ts.load_triviaqa(args.cache_dir)
    return ts.triviaqa_questions(data, args.n), {"config": "/".join(ts.TRIVIAQA_CONFIG),
                                                  "revision": ts.TRIVIAQA_REVISION, "split": ts.TRIVIAQA_SPLIT,
                                                  "population": len(data)}


def natural_questions(args: argparse.Namespace) -> tuple:
    snapshot = Path(args.source or raw_sources_dir() / NQ_DIR)
    nq.verify_shards(snapshot)
    questions, counts = nq.nq_questions(snapshot)
    return questions, {"repo": nq.REPO_ID, "revision": nq.REVISION, "population": counts}


def musique(args: argparse.Namespace) -> tuple:
    path = check_digest(args.source or raw_sources_dir() / MUSIQUE_DIR / ts.MUSIQUE["file"], ts.MUSIQUE["sha256"])
    return ts.musique_questions(path), {**ts.MUSIQUE, "population": "every dev question"}


BUILDERS = {"triviaqa": triviaqa, "nq": natural_questions, "musique": musique}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
    parser.add_argument("--n", type=int, help="TriviaQA only: --n 2000 gives the development subset (default: all "
                        "7,993 questions, permuted)")
    parser.add_argument("--source", help="NQ shard directory or MuSiQue JSONL (default: under data/raw)")
    parser.add_argument("--cache-dir", help="datasets cache directory for TriviaQA")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.n is not None and args.dataset != "triviaqa":
        parser.error("--n applies to TriviaQA only")
    out_dir = args.out_dir or transfer_set_dir(args.dataset if args.n is None else f"{args.dataset}_{args.n}")
    questions, audit = BUILDERS[args.dataset](args)
    write_table(out_dir / "questions.parquet", questions)
    contexts = ts.set_contexts(questions, args.workers)
    write_jsonl(out_dir / "contexts.jsonl", contexts)
    write_json(out_dir / "build_audit.json", {**audit, "n": len(questions), "seed": ts.SAMPLE_SEED})


if __name__ == "__main__":
    main()
