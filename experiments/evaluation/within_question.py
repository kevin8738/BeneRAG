"""Tables 12 and F.1 (Appendix F.2): decision exchange and within-question AUROC on repeated observations.

  score    build the router texts of the repeated generations and score them with the frozen checkpoints (CPU or GPU)
  analyze  decision exchange of seed-42 BeneRAG (Table 12, original 1,000 questions; all 3,500 questions) and
           within-question AUROC of BeneRAG and F-C with their difference (Table F.1, all questions and extension
           questions), plus BeneRAG minus unweighted F-B and minus the separately trained within-environment F-B
           control (fb_same-device) when its scores are present

Reads:  score: the repeated generations (JSONL rows {qid, block, rep, samples, conf, final, llm_f1}), the block log
        (JSON list of {block, stop}), the merged branch outputs (questions) and the checkpoints (--checkpoint);
        analyze: the score table, the router frame and the validation scores of benerag_s42.
Writes: score: <out-dir>/within_question/scores.parquet; analyze: <out-dir>/within_question.{json,md}.

Examples:
    python experiments/evaluation/within_question.py score --generations rep_gen.jsonl --blocks blocks.json \
        --checkpoint benerag=outputs/router/checkpoints/benerag_s42.pt --checkpoint fb=... --checkpoint fc=... \
        --checkpoint qb=... --checkpoint fb_same-device=...
    python experiments/evaluation/within_question.py analyze --scores outputs/evaluation/within_question/scores.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.analysis.within_question import observation_rows, repeated_observation_tables
from benerag.io import read_branch_outputs, read_json, read_jsonl
from benerag.paths import evaluation_dir, merged_branch_outputs_path, repeats_dir, run_stem
from benerag.policy import select_threshold
from benerag.router.frame import load_split
from benerag.router.score import score_checkpoint
from benerag.router.serialize import restrict_texts

ROUTERS = {"BeneRAG": "benerag", "F-B": "fb", "F-C": "fc", "Q-B": "qb", "F-B same device": "fb_same-device"}
QUESTION_ONLY = {"qb"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["score", "analyze"])
    add_input_arguments(ap)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--generations", default=str(repeats_dir() / "rep_gen.jsonl"), help="repeated generations JSONL")
    ap.add_argument("--blocks", default=str(repeats_dir() / "blocks.json"),
                    help="block log JSON of the repeated generation")
    ap.add_argument("--checkpoint", action="append", default=[], help="NAME=PATH with NAME in benerag, fb, fc, qb, "
                    "fb_same-device")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scores", default=None, help="score table (default <out-dir>/within_question/scores.parquet)")
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    args.scores = Path(args.scores or Path(args.out_dir) / "within_question" / "scores.parquet")
    return args


def score(args: argparse.Namespace) -> None:
    log = read_json(args.blocks)
    questions = read_branch_outputs(args.merged, None, ("qid", "question")).set_index("qid")["question"]
    rows = observation_rows(read_jsonl(args.generations), questions, [b["block"] for b in log])
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        if name in QUESTION_ONLY:
            unique = sorted(set(rows["q_text"]))
            mapping = dict(zip(unique, score_checkpoint(path, restrict_texts(unique, "question"), args.device),
                               strict=True))
            rows[f"score_{name}"] = rows["q_text"].map(mapping)
        else:
            rows[f"score_{name}"] = score_checkpoint(path, rows["text"].tolist(), args.device)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(args.scores, index=False)


def analyze(args: argparse.Namespace) -> None:
    rows = pd.read_parquet(args.scores)
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    rows["rag_f1"] = rows["qid"].map(test.set_index("qid")["rag_f1"])
    if rows["rag_f1"].isna().any():
        raise SystemExit("repeated questions are not all canonical test questions")
    columns = {label: f"score_{est}" for label, est in ROUTERS.items() if f"score_{est}" in rows}
    tau = select_threshold(registry_from_args(args).scores(run_stem("benerag"), "val", val["qid"]), val["llm_f1"],
                           val["rag_f1"])
    result = repeated_observation_tables(rows, columns, tau)
    t12, every, ext = result["table12"], result["tableF1"]["all"], result["tableF1"]["extension"]
    b = t12["BeneRAG"]
    lines = [f"Table 12 ({t12['n_questions']} questions, tau {tau}): BeneRAG F1 {b['normal']['F1']} (RR "
             f"{b['normal']['RR']}), exchanged {b['within_question_swap']['F1']}, original minus exchanged "
             f"{b['diff_normal_minus_swap']} {b['diff_ci95']}; {b['n_decision_changed_questions']} decision-changing "
             f"questions.",
             f"Table F.1 ({every['n_questions']} questions, {every['n_label_varying']} label-varying, "
             f"{every['n_pairs']} pairs): "
             + ", ".join(f"{k} {v['pooled_AUROC']:.4f}" for k, v in every["auroc"].items())
             + f"; decision exchange {every['decision_exchange']['diff']:+.4f}."]
    for name, subset in (("all", every), ("extension", ext)):
        lines += [f"- {name}: {k} {v['pooled_diff']:+.4f} [{v['pooled_ci95'][0]:+.4f}, {v['pooled_ci95'][1]:+.4f}]"
                  for k, v in (subset or {}).get("contrasts", {}).items()]
    write_result(args.out_dir, "within_question", result, "Repeated observations", lines)


MODES = {"score": score, "analyze": analyze}


def main() -> None:
    args = parse_args()
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
