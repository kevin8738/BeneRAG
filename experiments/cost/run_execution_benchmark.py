"""Table 16 and Figure 4 (Appendix G.5): execute one repetition of the end-to-end execution benchmark (GPU).

The measurement of Table 16 consists of, on one otherwise idle GPU and in this order:
  --rep 1 --methods all     all nine Qwen-based methods (the tables use this repetition)
  --rep 2 --methods fast    the seven methods other than SeaKR and Rowen-CL
  --rep 3 --methods fast
  run_selfrag_benchmark.py  the separate Self-RAG pass
Run freeze_benchmark_inputs.py first; an interrupted run resumes. No answer is scored here;
analyze_execution_benchmark.py scores the records afterwards.

Inputs:  --inputs questions.jsonl, operating_points.json, methods_config.json of freeze_benchmark_inputs.py;
         --corpus shared-corpus directory (BM25 index, passages, context budget)
Outputs: --runs rep<N>[_<tag>]/settings.json and rep<N>[_<tag>]/e2e.jsonl
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

from benerag.cost import benchmark, generator
from benerag.cost.pipelines import PIPELINES, ExecutionSystem, RetrievalBranch, Routers
from benerag.cost.protocol import checkpoint_sha256
from benerag.cost.question_routers import AdaptiveRagRouter, SkrRouter, TextRouter
from benerag.data.shared_corpus import SharedRetriever, context_budget, load_passages
from benerag.io import read_json, read_jsonl, sha256_file, write_json
from benerag.paths import cost_dir, shared_corpus_dir

BENCHMARK = cost_dir("execution_benchmark")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--methods", choices=sorted(benchmark.METHOD_SETS), required=True)
    ap.add_argument("--only", help="comma-separated subset of the chosen methods (smoke tests)")
    ap.add_argument("--pool", choices=["test", "val"], default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--inputs", type=Path, default=BENCHMARK / "inputs")
    ap.add_argument("--corpus", type=Path, default=shared_corpus_dir())
    ap.add_argument("--runs", type=Path, default=BENCHMARK / "runs")
    args = ap.parse_args()
    if (args.pool == "val" or args.only or args.limit) and not args.tag:
        ap.error("smoke runs (--pool val, --only, --limit) need --tag")
    return args


def load_questions(inputs: Path, pool: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Measured (qid, question) pairs and warm-up questions of a pool, in their fixed order."""
    rows = [r for r in read_jsonl(inputs / "questions.jsonl") if r["pool"] == pool]

    def role(name: str) -> list[dict]:
        return sorted((r for r in rows if r["role"] == name), key=lambda r: r["index"])

    return [(r["qid"], r["question"]) for r in role("measured")], [r["question"] for r in role("warmup")]


def verified(path: str, expected: str) -> str:
    if checkpoint_sha256(path) != expected:
        raise SystemExit(f"{path}: checkpoint differs from the frozen inputs")
    return path


def build_routers(methods: list[str], points: dict, config: dict, device: str) -> Routers:
    """Routers of the executed methods, each checked against the frozen checkpoint hash."""
    routers = Routers(seakr_layer=config["seakr"].get("layer_index"), seakr_delta=float(config["seakr"]["delta"]))
    builders = {
        "benerag": (("benerag_par", "benerag_seq"), lambda c: TextRouter(c["checkpoint"], device, c["tau"]), points),
        "qb": (("qb",), lambda c: TextRouter(c["checkpoint"], device, c["tau"]), points),
        "adaptive_rag": (("adaptive_rag",), lambda c: AdaptiveRagRouter(c["checkpoint"], device, c["tau"]), config),
        "skr": (("skr",), lambda c: SkrRouter(c["checkpoint"], device, c["tau"]), config),
    }
    for name, (users, build, source) in builders.items():
        if set(users) & set(methods):
            entry = source[name]
            verified(entry["checkpoint"], entry["checkpoint_sha256"])
            setattr(routers, name, build(entry))
    return routers


def load_system(args: argparse.Namespace, methods: list[str]) -> ExecutionSystem:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        generator.GENERATOR_NAME, revision=generator.GENERATOR_REVISION, use_fast=True
    )
    if tokenizer is None:
        raise SystemExit(f"Could not load tokenizer for {generator.GENERATOR_NAME}")
    if tokenizer.pad_token != generator.PAD_TOKEN:
        raise SystemExit(f"unexpected pad token {tokenizer.pad_token!r}")
    tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            generator.GENERATOR_NAME, revision=generator.GENERATOR_REVISION, dtype=torch.float16
        )
        .to(args.device)
        .eval()
    )
    retrieval = RetrievalBranch(
        SharedRetriever.load(args.corpus),
        load_passages(args.corpus),
        AutoTokenizer.from_pretrained(
            generator.PACK_TOKENIZER_NAME, revision=generator.PACK_TOKENIZER_REVISION, use_fast=True
        ),
        context_budget(args.corpus),
    )
    routers = build_routers(
        methods,
        read_json(args.inputs / "operating_points.json"),
        read_json(args.inputs / "methods_config.json"),
        args.device,
    )
    return ExecutionSystem(model, tokenizer, args.device, retrieval, routers)


def run_settings(
    args: argparse.Namespace, run_id: str, methods: list[str], system: ExecutionSystem, n_measured: int, n_warmup: int
) -> dict:
    import torch
    import transformers

    cuda = args.device.startswith("cuda")
    return {
        "run_id": run_id,
        "rep": args.rep,
        "pool": args.pool,
        "methods": methods,
        "n_questions": n_measured,
        "warmup_questions": n_warmup,
        "generator": generator.GENERATOR_NAME,
        "revision": generator.GENERATOR_REVISION,
        "dtype": "float16",
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device) if cuda else "cpu",
        "context_budget_tokens": system.retrieval.budget,
        "context_pack_tokenizer": generator.PACK_TOKENIZER_NAME,
        "seakr_layer_index": system.routers.seakr_layer,
        "seakr_delta": system.routers.seakr_delta,
        "eos_ids": system.eos_ids,
        "pad_id": system.pad_id,
        "generate_kwargs": {k: v.generate_kwargs(system.pad_id, system.eos_ids) for k, v in generator.CALLS.items()},
        "inputs_sha256": {
            name: sha256_file(args.inputs / name)
            for name in ("questions.jsonl", "operating_points.json", "methods_config.json")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
    }


def main() -> None:
    args = parse_args()
    methods = list(benchmark.METHOD_SETS[args.methods])
    if args.only:
        methods = [m for m in methods if m in args.only.split(",")]
    measured, warmup = load_questions(args.inputs, args.pool)
    measured = measured if args.limit is None else measured[: args.limit]
    warmup = warmup[: args.warmup]
    run_id = f"rep{args.rep}" + (f"_{args.tag}" if args.tag else "")
    out_dir = args.runs / run_id
    system = load_system(args, methods)
    write_json(out_dir / "settings.json", run_settings(args, run_id, methods, system, len(measured), len(warmup)))
    benchmark.run_benchmark(
        system,
        PIPELINES,
        methods,
        measured,
        warmup,
        out_dir / "e2e.jsonl",
        benchmark.RunMeta(run_id, args.rep, args.pool),
    )
    print(f"[{run_id}] done")


if __name__ == "__main__":
    main()
