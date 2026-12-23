"""Table 1 and Appendix E.1: GPT-4.1 semantic re-evaluation (prepare the requests, judge them, score the judgments).

  prepare  sample 1,000 canonical test questions and write the judge requests (CPU, no API)
  judge    send the requests to GPT-4.1 (1,000 calls; needs --confirm-api and OPENAI_API_KEY); appends judgments
  score    score the stored judgments for BeneRAG seeds 42-46 at their validation taus and average the per-seed
           accuracies and subset sizes (Table 1; CPU, no API)

Reads:  the router frame, the merged branch outputs (--merged), the requests / judgments JSONL and, for score, the
        score files of benerag for seeds 42-46.
Writes: <out-dir>/judge/requests.jsonl (+ manifest), <out-dir>/judge/judgments.jsonl and
        <out-dir>/semantic_judge.{json,md}.

Examples:
    python experiments/evaluation/semantic_judge.py prepare
    python experiments/evaluation/semantic_judge.py judge --confirm-api --workers 8
    python experiments/evaluation/semantic_judge.py score --judgments outputs/evaluation/judge/judgments.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from benerag.analysis.decisions import frozen_decisions
from benerag.analysis.judge import (
    JUDGE_MODEL,
    JUDGE_PARAMS,
    judge_one,
    judge_requests,
    judged_sample,
    judgment_table,
    policy_judgments,
    router_free_metrics,
    seed_mean,
)
from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.io import dumps_json, read_branch_outputs, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from benerag.paths import evaluation_dir, merged_branch_outputs_path
from benerag.router import SEEDS
from benerag.router.frame import load_split

BRANCH_COLUMNS = ("qid", "dataset", "question", "gold_answers", "llm_answers", "rag_answer")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prepare", "judge", "score"])
    add_input_arguments(ap)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--requests", default=None, help="default <out-dir>/judge/requests.jsonl")
    ap.add_argument("--judgments", default=None, help="default <out-dir>/judge/judgments.jsonl")
    ap.add_argument("--confirm-api", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    args.requests = Path(args.requests or Path(args.out_dir) / "judge" / "requests.jsonl")
    args.judgments = Path(args.judgments or Path(args.out_dir) / "judge" / "judgments.jsonl")
    return args


def sample(args: argparse.Namespace) -> pd.DataFrame:
    test = load_split(args.frame, "test", ["qid", "dataset"])
    return judged_sample(read_branch_outputs(args.merged, test["qid"], BRANCH_COLUMNS))


def request_manifest(path: Path, n: int) -> dict:
    return {"n": n, "requests_sha256": sha256_file(path), "judge_model": JUDGE_MODEL, "params": JUDGE_PARAMS}


def checked_judgments(
    args: argparse.Namespace, requests: list[dict], *, preparing: bool = False
) -> tuple[str, list[dict]]:
    """Bind every judgment to the current answers, A/B order, prompts and judge settings."""
    if not preparing:
        manifest = read_json(args.requests.with_suffix(".manifest.json"))
        if manifest != request_manifest(args.requests, len(requests)) or read_jsonl(args.requests) != requests:
            raise ValueError("Judge requests or settings changed. Prepare a new run in a separate output directory.")
    digest = hashlib.sha256(dumps_json([requests, JUDGE_MODEL, JUDGE_PARAMS], indent=None).encode()).hexdigest()
    records = read_jsonl(args.judgments) if args.judgments.exists() else []
    seen = set()
    expected = {r["qid"]: r["llm_is_A"] for r in requests}
    if len(expected) != len(requests):
        raise ValueError("Duplicate question IDs in judge requests.")
    for record in records:
        qid = record.get("qid")
        if (
            record.get("run_sha256") != digest
            or qid not in expected
            or qid in seen
            or record.get("llm_is_A") != expected[qid]
        ):
            raise ValueError(
                f"{args.judgments}: duplicate or incompatible judgment for {qid}. Use a new output directory."
            )
        if any(record.get(field) not in (0, 1, 2) for field in ("llm_rating", "rag_rating")):
            raise ValueError(f"{args.judgments}: invalid rating for {qid}")
        seen.add(qid)
    return digest, records


def prepare(args: argparse.Namespace) -> None:
    requests = judge_requests(sample(args))
    checked_judgments(args, requests, preparing=True)
    write_jsonl(args.requests, requests)
    write_json(args.requests.with_suffix(".manifest.json"), request_manifest(args.requests, len(requests)))


def judge(args: argparse.Namespace) -> None:
    if not args.confirm_api:
        raise SystemExit("refused: pass --confirm-api to send the requests to the judge model")
    requests = judge_requests(sample(args))
    digest, records = checked_judgments(args, requests)
    done = {r["qid"] for r in records}
    todo = [r for r in requests if r["qid"] not in done]
    if not todo:
        return
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    lock = threading.Lock()
    args.judgments.parent.mkdir(parents=True, exist_ok=True)

    def run(request: dict) -> bool:
        record = judge_one(client, request)
        if record is None:
            print(f"no valid judgment for {request['qid']}", flush=True)
            return False
        with lock, args.judgments.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**record, "run_sha256": digest}) + "\n")

        return True

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        missing = len(todo) - sum(pool.map(run, todo))
    if missing:
        raise SystemExit(f"{missing} judgment(s) missing. Rerun judge to retry only the missing rows.")


def score(args: argparse.Namespace) -> None:
    drawn = sample(args)
    _, records = checked_judgments(args, judge_requests(drawn))
    if len(records) != len(drawn):
        raise ValueError(f"{args.judgments}: {len(drawn) - len(records)} judgments missing")
    judged = judgment_table(records, drawn["qid"])
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    token_benefit = test.set_index("qid").loc[judged["qid"], "y_benefit"].to_numpy(int)
    registry = registry_from_args(args)
    per_seed, taus = {}, {}
    for seed in SEEDS:
        use, taus[seed] = frozen_decisions(registry, val, test, seed=seed)
        per_seed[seed] = policy_judgments(judged, pd.Series(use, index=test["qid"]).loc[judged["qid"]].to_numpy())
    result = {
        "router_free": router_free_metrics(judged, token_benefit),
        "mean5": seed_mean(per_seed),
        "taus": taus,
        "judgments_sha256": sha256_file(args.judgments),
    }
    rf, m5 = result["router_free"], result["mean5"]
    lines = [
        f"Token-F1 vs judge benefit-label agreement {rf['benefit_label_agreement']:.4f}.",
        "",
        "| Policy | semantic (all) | lenient (all) |",
        "|---|---|---|",
        f"| Always LLM | {rf['Always LLM semantic']:.4f} | {rf['Always LLM lenient']:.4f} |",
        f"| Always RAG | {rf['Always RAG semantic']:.4f} | {rf['Always RAG lenient']:.4f} |",
        f"| BeneRAG (5-seed mean) | {m5['semantic all BeneRAG']:.4f} | {m5['lenient all BeneRAG']:.4f} |",
        "",
        f"Skipped subset (mean n {m5['n_skip']:.1f}): Always RAG {m5['semantic skipped Always RAG']:.4f} / "
        f"{m5['lenient skipped Always RAG']:.4f}, BeneRAG {m5['semantic skipped BeneRAG']:.4f} / "
        f"{m5['lenient skipped BeneRAG']:.4f}.",
        f"Invoked subset (mean n {m5['n_invoke']:.1f}): {m5['semantic invoked BeneRAG']:.4f} / "
        f"{m5['lenient invoked BeneRAG']:.4f}.",
    ]
    write_result(args.out_dir, "semantic_judge", result, "GPT-4.1 semantic re-evaluation", lines)


MODES = {"prepare": prepare, "judge": judge, "score": score}


def main() -> None:
    args = parse_args()
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
