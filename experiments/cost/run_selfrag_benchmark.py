"""Table 16 Self-RAG row (Appendix G.5): separate Self-RAG pass of the execution benchmark (GPU).

Runs after the Qwen-based repetitions. Self-RAG uses its own generator (selfrag/selfrag_llama2_7b, float16) and the
``benerag.baselines.selfrag`` implementation with the ``short_answer`` prompt style, the official reflection tokens,
retrieval threshold 0.2 and at most 100 new tokens, on the same questions, warm-up, device and timer as the other
methods. Passages come from the shared BM25 corpus.

The pinned Self-RAG checkpoint is loaded with ``weights_only=True`` and the Transformers safety checks enabled.

Inputs:  --inputs questions.jsonl of freeze_benchmark_inputs.py; --corpus shared-corpus directory
Outputs: --runs selfrag[_<tag>]/settings.json and selfrag[_<tag>]/e2e.jsonl

Example:
    python experiments/cost/run_selfrag_benchmark.py --device cuda:0
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

from benerag.baselines import selfrag
from benerag.cost.selfrag_pass import CountingModel, SharedPassages, run_selfrag_pass
from benerag.data.shared_corpus import SharedRetriever, load_passages
from benerag.io import read_jsonl, write_json
from benerag.paths import cost_dir, shared_corpus_dir

PROMPT_STYLE = "short_answer"
SELFRAG_SETTINGS = {
    "prompt_style": PROMPT_STYLE,
    "official_tokens": True,
    "retrieve_threshold": selfrag.RETRIEVE_THRESHOLD,
    "max_new_tokens": selfrag.MAX_NEW_TOKENS,
    "passages": "shared BM25 top-3; the first two are scored and generated from",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=["test", "val"], default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--inputs", type=Path, default=cost_dir("execution_benchmark", "inputs"))
    ap.add_argument("--corpus", type=Path, default=shared_corpus_dir())
    ap.add_argument("--runs", type=Path, default=cost_dir("execution_benchmark", "runs"))
    args = ap.parse_args()
    if (args.pool == "val" or args.limit) and not args.tag:
        ap.error("smoke runs (--pool val, --limit) need --tag")
    return args


def questions(path: Path, pool: str, role: str) -> list[tuple[str, str]]:
    """(qid, question) of one role (measured / warmup) of a question pool, in benchmark order."""
    rows = sorted((r for r in read_jsonl(path) if r["pool"] == pool and r["role"] == role), key=lambda r: r["index"])
    return [(r["qid"], r["question"]) for r in rows]


def main() -> None:
    args = parse_args()
    import torch

    measured = questions(args.inputs / "questions.jsonl", args.pool, "measured")
    measured = measured if args.limit is None else measured[: args.limit]
    warmup = questions(args.inputs / "questions.jsonl", args.pool, "warmup")[: args.warmup]

    engine = selfrag.SelfRAGEngine(args.device, style=PROMPT_STYLE)
    counter = CountingModel(engine.model, engine.tokenizer.eos_token_id)
    engine.model = counter
    passages = SharedPassages(SharedRetriever.load(args.corpus), load_passages(args.corpus))
    device = engine.device

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(question: str, qid: str) -> dict:
        return selfrag.answer_question(engine, question, lambda k: passages.retrieve(question, k, qid))

    run_id = "selfrag" + (f"_{args.tag}" if args.tag else "")
    out_dir = args.runs / run_id
    write_json(
        out_dir / "settings.json",
        {
            "run_id": run_id,
            "pool": args.pool,
            "n_questions": len(measured),
            "warmup_questions": len(warmup),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
            **SELFRAG_SETTINGS,
        },
    )
    run_selfrag_pass(run, counter, synchronize, measured, warmup, out_dir / "e2e.jsonl", args.pool)
    print(f"[{run_id}] done")


if __name__ == "__main__":
    main()
