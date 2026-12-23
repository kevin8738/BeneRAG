"""Appendix A.1, Table 4 / Appendix H.1 and Appendix H.9: one generation job (llm, conf or rag) of a local generator.

Branch generators run the Appendix A.1 protocol over the source inputs of the canonical split (five samples, chunk
seeding, first-token confidence values; default batch sizes 48 / 256 / 128, and since fp16 outputs can depend on the
batch composition, every run records its batch size in its settings file):
  --generator qwen35_9b   the source generator (with --inputs, also the dataset-transfer suite of Appendix H.7)
  --generator qwen25_7b   Qwen2.5-7B-Instruct: its test rows are the Table 4 / Appendix H.1 target observations, all
                          rows give the Appendix H.9 source frame (merge_branch_outputs.py, build_frame.py)
Open-weight targets of Appendix H.1: --generator llama|phi|exaone over the target inputs (process seeding with seed
42, three samples, raw confidence only); extra samples 4-5 for Appendix I.1: --k 2 --seed 43 --set test. The greedy
path check of Appendix I.1 regenerates the first N test rows (--job rag --set test --limit N). ``--shard i/n`` splits
the work locally (merge target shards with merge_generation_shards.py). Confidence prompts need the llm outputs
(--first-samples, default: the generator's llm outputs or the suite's llm.jsonl for <suite>/conf.jsonl).

Inputs:  branch generators: <data>/branches/inputs.parquet (build_source_inputs.py); targets: <data>/targets/inputs.jsonl
Outputs: branch generators: <raw dir>/<job>_<shard>.jsonl (qwen35_9b: <data>/branches/raw/, qwen25_7b:
         <data>/branches/raw_qwen25_7b/); targets: <data>/targets/observations/<generator>_<job>[_extra][_<shard>].jsonl;
         partial runs use checks/ under the same directory (except the Appendix I.1 extra samples);
         --seed other than 42 or 43 adds _s<seed> to process-seeded target filenames;
         generation_settings_<output stem>.json next to every output
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

from benerag.generation.confidence import parse_first_token
from benerag.generation.hf import (
    JobRunner,
    Shard,
    first_samples,
    load_model,
    load_tokenizer,
    read_inputs,
    run_job,
    set_deterministic,
)
from benerag.generation.settings import (
    BRANCH_BATCH_SIZES,
    EXTRA_SAMPLES_SEED,
    GENERATORS,
    QWEN25_GENERATOR,
    SOURCE_GENERATOR,
    TARGET_SEED,
)
from benerag.paths import observations_dir, qwen25_raw_dir, raw_branches_dir, source_inputs_path, targets_dir

TARGET_BATCH_SIZE = 48
# Raw-output directory of each branch generator; both read the source inputs of the canonical split.
BRANCH_RAW_DIRS: dict[str, Callable[[], Path]] = {SOURCE_GENERATOR: raw_branches_dir, QWEN25_GENERATOR: qwen25_raw_dir}
EXTRA_SOURCES = {"llm": lambda rows, args: {},
                 "rag": lambda rows, args: dict(zip(rows["qid"], rows["context"], strict=True)),
                 "conf": lambda rows, args: first_samples(args.first_samples or default_first_samples(args))}


def default_inputs(generator: str) -> Path:
    """Source inputs (canonical split) for the branch generators, the target inputs for the other generators."""
    return source_inputs_path() if generator in BRANCH_RAW_DIRS else targets_dir() / "inputs.jsonl"


def default_output(generator: str, job: str, seed: int, shard: Shard, limit: int | None = None,
                   subset: str | None = None) -> Path:
    """Keep partial runs outside full-output globs, preserving Appendix I.1 paths."""
    branch = generator in BRANCH_RAW_DIRS
    directory = BRANCH_RAW_DIRS[generator]() if branch else observations_dir()
    stem = job if branch else f"{generator}_{job}"
    if not branch and seed != TARGET_SEED:
        stem += "_extra" if seed == EXTRA_SAMPLES_SEED else f"_s{seed}"
    extra_samples = not branch and job == "llm" and seed == EXTRA_SAMPLES_SEED and subset == "test"
    if limit is not None or (subset and not extra_samples):
        directory /= "checks"
        if subset and not (subset == "test" and limit is not None):
            if Path(subset).name != subset:
                raise ValueError("set name cannot contain a path")
            stem += f"_{subset}"
        if limit is not None:
            stem += f"_{limit}"
    if branch or shard.count > 1:
        stem += f"_{shard.tag}"
    return directory / f"{stem}.jsonl"


def default_first_samples(args: argparse.Namespace) -> list[Path]:
    """The transfer suite's samples or the generator's default outputs (all shards)."""
    if args.inputs is not None and args.out is not None and args.out.name == "conf.jsonl":
        return [args.out.with_name("llm.jsonl")]
    if args.limit or args.set:
        samples = default_output(args.generator, "llm", args.seed, Shard.parse(args.shard), args.limit, args.set)
        if samples.exists():
            return [samples]
    if args.generator in BRANCH_RAW_DIRS:
        return sorted(BRANCH_RAW_DIRS[args.generator]().glob("llm_*.jsonl"))
    return [default_output(args.generator, "llm", args.seed, Shard())]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", default=SOURCE_GENERATOR, choices=sorted(k for k, g in GENERATORS.items()
                                                                                if g.backend == "hf"))
    parser.add_argument("--job", required=True, choices=["llm", "conf", "rag"])
    parser.add_argument("--inputs", type=Path, help="parquet or JSONL with qid, question[, context] (default: the "
                        "source inputs for the branch generators, the target inputs otherwise)")
    parser.add_argument("--first-samples", type=Path, nargs="*", default=[],
                        help="llm outputs for conf (default: suite llm.jsonl or the generator's llm outputs)")
    parser.add_argument("--out", type=Path, help="output JSONL (default: <raw dir>/<job>_<shard>.jsonl for the branch "
                        "generators, <observations>/<generator>_<job>[_extra][_<shard>].jsonl otherwise)")
    parser.add_argument("--set", help="keep only input rows of this set (target inputs have a 'set' column)")
    parser.add_argument("--limit", type=int, help="first N input rows only (e.g. a greedy path check)")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch-size", type=int,
                        help=f"default: {BRANCH_BATCH_SIZES} for the branch generators, else {TARGET_BATCH_SIZE}")
    parser.add_argument("--k", type=int, help="samples per question (default: the generator's K)")
    parser.add_argument("--seed", type=int, default=TARGET_SEED, help="process seed (process-seeded generators)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-path", help="local snapshot directory instead of the registry id")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive number of rows")
    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    spec = GENERATORS[args.generator]
    branch = args.generator in BRANCH_RAW_DIRS
    shard = Shard.parse(args.shard)
    rows = read_inputs(args.inputs or default_inputs(args.generator))
    if args.set:
        rows = rows[rows["set"].eq(args.set)].reset_index(drop=True)
    if args.limit:
        rows = rows.head(args.limit)
    out = args.out or default_output(args.generator, args.job, args.seed, shard, args.limit, args.set)
    tokenizer = load_tokenizer(spec, args.model_path)
    model = load_model(spec, args.device, args.model_path)
    if spec.seeding == "chunk":
        set_deterministic()
    parse = parse_first_token if branch else None
    batch_size = args.batch_size or (BRANCH_BATCH_SIZES[args.job] if branch else TARGET_BATCH_SIZE)
    runner = JobRunner(spec, args.job, tokenizer, model, batch_size, args.k or spec.k_samples, parse, args.model_path)
    run_job(runner, rows, EXTRA_SOURCES[args.job](rows, args), out, args.device, spec.seeding, shard, args.seed)


if __name__ == "__main__":
    main()
