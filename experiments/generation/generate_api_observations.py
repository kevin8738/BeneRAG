"""Table 4 / Appendix H.1 and Appendix I.1: GPT-4.1 or Claude Sonnet 4.5 observations on the canonical test questions.

Paid API calls, sent only with ``--confirm-api``. Jobs of both targets: ``llm`` (three samples) and ``rag``. Confidence
about the first sample of the llm output: ``conf`` for GPT-4.1 (8 tokens) and ``conf_requery`` for Claude Sonnet 4.5
(pinned snapshot, at most 1,024 tokens; Appendix H.1). ``extra``: GPT-4.1 samples 4-5 of Appendix I.1 (seed 43).
Requests cover the canonical test questions of the target inputs. Keys come from ``OPENAI_API_KEY`` and
``ANTHROPIC_API_KEY``. Rows already in the output file are skipped, so running the job again retries only the failed
rows.

Inputs:  <data>/targets/inputs.jsonl (build_target_inputs.py); conf jobs: the llm output (--first-samples)
Outputs: <data>/targets/observations/<generator>_<job>.jsonl (<generator>_llm_extra.jsonl,
         <generator>_conf_requery.jsonl); runs with --limit N use checks/<output stem>_N.jsonl.

Example:
    python experiments/generation/generate_api_observations.py --generator gpt41 --job llm --confirm-api
    python experiments/generation/generate_api_observations.py --generator claude --job conf_requery --limit 20 --confirm-api
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benerag.generation.api import BACKENDS, run_api_job
from benerag.generation.hf import first_samples, read_inputs
from benerag.generation.settings import GENERATORS
from benerag.paths import observations_dir, targets_dir

OUTPUT_NAMES = {"conf_requery": "{generator}_conf_requery.jsonl", "extra": "{generator}_llm_extra.jsonl"}
EXTRA_SOURCES = {
    "rag": lambda rows, args: dict(zip(rows["qid"], rows["context"], strict=True)),
    "conf": lambda rows, args: first_samples(first_sample_files(args)),
    "conf_requery": lambda rows, args: first_samples(first_sample_files(args)),
}


def first_sample_files(args: argparse.Namespace) -> list[Path]:
    """No-retrieval outputs whose first samples the confidence prompts ask about."""
    if args.first_samples:
        return args.first_samples
    samples = output_file(args, "llm")
    if args.limit is not None and not samples.exists():
        samples = observations_dir() / f"{args.generator}_llm.jsonl"
    return [samples]


def output_file(args: argparse.Namespace, job: str | None = None) -> Path:
    """Keep checks and partial runs separate from the full observations."""
    job = job or args.job
    name = OUTPUT_NAMES.get(job, "{generator}_{job}.jsonl").format(generator=args.generator, job=job)
    if args.limit is not None:
        return observations_dir() / "checks" / f"{Path(name).stem}_{args.limit}.jsonl"
    return observations_dir() / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", required=True, choices=["gpt41", "claude"])
    parser.add_argument("--job", required=True, choices=["llm", "conf", "rag", "extra", "conf_requery"])
    parser.add_argument(
        "--inputs",
        type=Path,
        default=targets_dir() / "inputs.jsonl",
        help="target inputs (qid, set, question, context; experiments/data/build_target_inputs.py)",
    )
    parser.add_argument(
        "--first-samples",
        type=Path,
        nargs="*",
        default=[],
        help="llm outputs (conf jobs; default <observations>/<generator>_llm.jsonl)",
    )
    parser.add_argument("--limit", type=int, help="first N test rows only (the greedy path check of Appendix I.1)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--confirm-api", action="store_true", help="send the paid API requests")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive number of test rows")
    spec = GENERATORS[args.generator]
    if args.job not in BACKENDS[spec.backend].requests:
        parser.error(f"{args.generator} has no job {args.job}")
    if not args.confirm_api:
        raise SystemExit("refused: pass --confirm-api to send the paid API requests")
    generator = BACKENDS[spec.backend](spec.model)
    rows = read_inputs(args.inputs)
    rows = rows[rows["set"].eq("test")]
    rows = rows.head(args.limit) if args.limit else rows
    extra = EXTRA_SOURCES.get(args.job, lambda _rows, _args: {})(rows, args)
    out = args.out or output_file(args)
    failures = run_api_job(generator, args.job, rows.to_dict("records"), extra, out, args.workers)
    if failures:
        raise SystemExit(f"Failed rows: {failures}. Run the same command again to retry them.")
    print("All requested rows complete.")


if __name__ == "__main__":
    main()
