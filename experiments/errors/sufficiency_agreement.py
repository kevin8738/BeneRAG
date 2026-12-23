"""Appendix I.1 (text after Table I.3): GPT-4.1 sufficient-context judgments vs the alias-presence proxy.

``cases``  writes the judge inputs for every source-generator router error (``judge_cases.csv``) and the judge
           instructions (``judge_prompt.txt``) with the judge settings (``judge_settings.json``: gpt-4.1,
           temperature 0, seed 42, JSON output, at most 1,200 tokens, one call per case). No API call is made.
``judge``  sends every case to GPT-4.1 (one paid call per case, 1,243 for the source BeneRAG router; needs
           --confirm-api and OPENAI_API_KEY) and appends one validated judgment per case to ``judgments.jsonl``.
           Each record is bound to the hashes of the case and instruction files, so an interrupted run resumes
           with the cases that have no judgment.
``agree``  scores the judgments (qid, error_type and judgment.context_sufficiency of each record) against the
           taxonomy case frame: agreement, Cohen's kappa and the alias-present / alias-absent tables. No API call is
           made.

Inputs:  cases: --branch-outputs, --frame, --split, --contexts, --scores, --val-scores or --tau;
         judge: --cases-dir with judge_cases.csv and judge_prompt.txt of ``cases``;
         agree: --cases cases_qwen35.csv of error_taxonomy.py, --labels judgments.jsonl of ``judge``
Outputs: cases: --out-dir judge_cases.csv, judge_prompt.txt, judge_settings.json; judge: --judgments
         judgments.jsonl and judgments.summary.json; agree: --out sufficiency_agreement.json

Examples:
    python experiments/errors/sufficiency_agreement.py cases
    python experiments/errors/sufficiency_agreement.py judge --confirm-api --workers 8
    python experiments/errors/sufficiency_agreement.py agree
"""

from __future__ import annotations

import argparse
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from benerag.analysis.error_taxonomy import read_contexts, source_rows
from benerag.analysis.errors import (
    JUDGE_PROMPT,
    JUDGE_SETTINGS,
    error_labels,
    judge_case,
    judgment_binding,
    judgment_summary,
    read_judge_cases,
    read_judgments,
    read_sufficiency_labels,
    sufficiency_agreement,
    sufficiency_judge_cases,
)
from benerag.io import append_records, read_scores, read_table, write_json
from benerag.paths import (
    canonical_frame_path,
    canonical_split_path,
    distractor_contexts_path,
    errors_dir,
    merged_branch_outputs_path,
    run_stem,
    score_file,
    scores_dir,
)
from benerag.policy import router_threshold


def cmd_cases(args: argparse.Namespace) -> None:
    args.tau = router_threshold(args.tau, args.frame, args.split, args.val_scores, args.score_column)
    split = read_table(args.split)
    qids = split.loc[split.split.eq("test"), "qid"].tolist()
    rows = source_rows(args.branch_outputs, args.frame, qids)
    scores = read_scores(args.scores, qids, args.score_column)
    labels = error_labels(scores > args.tau, rows.llm_f1.to_numpy(float), rows.rag_f1.to_numpy(float))
    contexts = read_contexts(args.contexts, [q for q, label in zip(qids, labels, strict=True) if label])
    cases = sufficiency_judge_cases(rows, scores, args.tau, contexts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out_dir / "judge_cases.csv", index=False, encoding="utf-8")
    with open(args.out_dir / "judge_prompt.txt", "w", encoding="utf-8") as stream:
        stream.write(JUDGE_PROMPT)
    write_json(args.out_dir / "judge_settings.json", JUDGE_SETTINGS)
    print(f"{len(cases)} judge cases -> {args.out_dir}", cases.error_type.value_counts().to_dict())


def judge_pending(cases: list[dict], prompt: str, binding: dict, out: Path, workers: int) -> dict[str, dict]:
    """Judge the cases on a thread pool; each valid judgment is appended to ``out`` as soon as it arrives."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=3)
    lock, judged = threading.Lock(), {}

    def one(case: dict) -> None:
        try:
            record = judge_case(client, case, prompt, binding)
        except Exception as error:
            print(f"no valid judgment for {case['qid']}: {type(error).__name__}", flush=True)
            return
        with lock:
            append_records(out, [record])
            judged[record["qid"]] = record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, cases))
    return judged


def cmd_judge(args: argparse.Namespace) -> None:
    if not args.confirm_api:
        raise SystemExit("refused: pass --confirm-api to send the judge cases to GPT-4.1 (one paid call per case)")
    cases_path, prompt_path = args.cases_dir / "judge_cases.csv", args.cases_dir / "judge_prompt.txt"
    cases = read_judge_cases(cases_path)
    prompt = prompt_path.read_text(encoding="utf-8")
    if prompt != JUDGE_PROMPT:
        raise SystemExit(f"{prompt_path} is not the judge instructions of Appendix I.1")
    binding = judgment_binding(cases_path, prompt_path)
    judged = read_judgments(args.judgments, binding) if args.judgments.exists() else {}
    todo = [case for case in cases.to_dict("records") if case["qid"] not in judged]
    print(f"{len(judged)} of {len(cases)} cases judged, {len(todo)} to judge", flush=True)
    if todo:
        judged.update(judge_pending(todo, prompt, binding, args.judgments, args.workers))
    if len(judged) < len(cases):
        raise SystemExit(f"{len(cases) - len(judged)} cases have no valid judgment; run judge again to resume")
    summary = {"binding": binding, **judgment_summary(cases, judged)}
    write_json(args.judgments.with_suffix(".summary.json"), summary)
    print(f"{summary['n']} judgments -> {args.judgments}", summary["context_sufficiency"])


def cmd_agree(args: argparse.Namespace) -> None:
    cases = pd.read_csv(args.cases, dtype={"qid": str}, encoding="utf-8-sig", keep_default_na=False)
    result = sufficiency_agreement(cases, read_sufficiency_labels(args.labels))
    write_json(args.out, result)
    print(f"agreement {result['agreement_gold_vs_sufficient']} kappa {result['kappa']} over {result['n_errors']} "
          f"errors -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cases")
    p.add_argument("--branch-outputs", type=Path, default=merged_branch_outputs_path())
    p.add_argument("--frame", type=Path, default=canonical_frame_path())
    p.add_argument("--split", type=Path, default=canonical_split_path())
    p.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    p.add_argument("--scores", type=Path, default=scores_dir() / "benerag_s42_test.csv")
    p.add_argument("--score-column", default="score")
    p.add_argument("--tau", type=float, default=None, help="router threshold (default: the paper rule on --val-scores)")
    p.add_argument("--val-scores", type=Path, default=score_file(run_stem("benerag"), "val"))
    p.add_argument("--out-dir", type=Path, default=errors_dir("sufficiency"))
    p = sub.add_parser("judge")
    p.add_argument("--cases-dir", type=Path, default=errors_dir("sufficiency"),
                   help="directory with judge_cases.csv and judge_prompt.txt written by cases")
    p.add_argument("--judgments", type=Path, default=errors_dir("sufficiency", "judgments.jsonl"))
    p.add_argument("--confirm-api", action="store_true", help="required: one paid GPT-4.1 call per case")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("agree")
    p.add_argument("--cases", type=Path, default=errors_dir("taxonomy", "cases_qwen35.csv"))
    p.add_argument("--labels", type=Path, default=errors_dir("sufficiency", "judgments.jsonl"))
    p.add_argument("--out", type=Path, default=errors_dir("sufficiency_agreement.json"))
    args = ap.parse_args()
    {"cases": cmd_cases, "judge": cmd_judge, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
