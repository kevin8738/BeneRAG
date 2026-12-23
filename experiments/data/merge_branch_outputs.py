"""Appendix A.1: merge the raw outputs of a branch generator into its merged branch-output CSV (canonical split).

Checks first that the llm / conf / rag outputs cover the canonical split exactly (five samples per llm row) and that
every shard recorded the registry's decoding, model, pinned Hub commit and stop tokens. ``--generator qwen35_9b`` is
the source generator; ``--generator qwen25_7b`` merges Qwen2.5-7B-Instruct, the generator-transfer target of Table 4
and Appendix H.1 and the source generator of Appendix H.9.

Inputs: raw outputs of experiments/generation/generate_branches.py, data/corpus/source_questions.csv, the canonical
split. Outputs: the merged branch-output CSV (read by experiments/router/build_frame.py) and its manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.data.branches import QUESTION_COLUMNS, check_generation_settings, load_raw_branches, merge_branch_outputs
from benerag.data.corpus import read_source_questions, split_rows
from benerag.generation.settings import BRANCH_GENERATORS, GENERATORS, SOURCE_GENERATOR, source_settings_check
from benerag.io import sha256_file, write_json, write_table
from benerag.paths import (
    canonical_split_path,
    merged_branch_outputs_path,
    qwen25_branch_outputs_path,
    qwen25_raw_dir,
    raw_branches_dir,
    source_questions_path,
)
from benerag.router.frame import read_split

# Default raw-output directory and merged CSV of each branch generator.
DEFAULT_PATHS = {
    "qwen35_9b": (raw_branches_dir, merged_branch_outputs_path),
    "qwen25_7b": (qwen25_raw_dir, qwen25_branch_outputs_path),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", choices=BRANCH_GENERATORS, default=SOURCE_GENERATOR)
    parser.add_argument("--raw-dir", type=Path, help="default: the generator's raw-output directory")
    parser.add_argument("--corpus", type=Path, default=source_questions_path(), help="source question table")
    parser.add_argument("--split", type=Path, default=canonical_split_path())
    parser.add_argument("--out", type=Path, help="default: the generator's merged branch-output CSV")
    args = parser.parse_args()
    raw_dir_of, out_of = DEFAULT_PATHS[args.generator]
    raw_dir, out = args.raw_dir or raw_dir_of(), args.out or out_of()
    split = read_split(args.split)
    spec = GENERATORS[args.generator]
    if spec.eos_tokens is None or spec.revision is None:
        raise SystemExit(f"Missing EOS tokens or revision for branch generator {args.generator}")
    problems = check_generation_settings(
        raw_dir, source_settings_check(args.generator), list(spec.eos_tokens), spec.model, spec.revision
    )
    if problems:
        raise SystemExit("generation settings differ:\n  " + "\n  ".join(problems))
    raw = load_raw_branches(raw_dir, set(split))
    questions = split_rows(read_source_questions(args.corpus, QUESTION_COLUMNS), split)
    merged = merge_branch_outputs(questions, raw)
    write_table(out, merged)
    write_json(
        out.with_suffix(".manifest.json"),
        {"generator": args.generator, "rows": len(merged), "sha256": sha256_file(out)},
    )


if __name__ == "__main__":
    main()
