"""Tables 6, 19 and 20 (Appendices B.2, H.4 and H.5): frozen routers under changed retrieval conditions (CPU).

  retrieval_sensitivity  Table 6 (chunk window, top-k, context length; HotpotQA RAG F1 per row)
  context_robustness     Table 19 (2,000-character context, HotpotQA partial evidence)
  ratio_sweep            Table 20 (distractor ratio 1:0, 1:1, 1:2, 1:5)

Router decisions and thresholds are fixed to the canonical validation choice (BeneRAG: tau 0.57); only the
retrieval answers change. Each row reports RAG F1 and U_call, every router's F1, RR, U_call and served-minus-RAG F1
gap, and the HotpotQA RAG F1 (last column of Table 6); the Table 6 caption value is the Always LLM HotpotQA F1.

Inputs:  --canonical-frame; --corpus gold answers; --router NAME=STEM frozen router scores (default BeneRAG seed 42);
         --answers-root protocols/<protocol>/rag_answers.parquet of collect_rag_answers.py
Outputs: --out-dir <table>.json, <table>.md

Example:
  python experiments/protocols/frozen_condition_tables.py --table ratio_sweep
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benerag.io import ScoreSource, read_table, write_json
from benerag.paths import (
    canonical_frame_path,
    protocol_answers_path,
    protocol_results_dir,
    run_stem,
    score_stem,
    source_questions_path,
)
from benerag.protocols.collect import answer_scores
from benerag.protocols.evaluation import Condition, SplitOutcomes, frozen_condition_table
from benerag.protocols.loading import frame_outcomes, frozen_thresholds, read_gold
from benerag.protocols.registry import RETRIEVAL_SENSITIVITY_CONFIGS
from benerag.protocols.report import frozen_condition_markdown, num

HOTPOT = "hotpot_qa"


class AnswerScores:
    """Protocol retrieval F1 aligned to the canonical test questions."""

    def __init__(self, test: SplitOutcomes, gold: dict[str, object], answers: Callable[[str], str | Path]):
        self.test, self.gold, self.answers = test, gold, answers

    def aligned(self, protocol: str, config: str | None = None, split: str | None = None) -> np.ndarray:
        table = read_table(self.answers(protocol))
        if split is not None:
            table = table[table["split"] == split]
        f1 = answer_scores(table, self.gold, config)
        return np.array([f1.get(q, np.nan) for q in self.test.qids])


def retrieval_sensitivity(test: SplitOutcomes, scores: AnswerScores) -> list[Condition]:
    conditions = [Condition("Canonical (420/280, top-3, 700 chars)", test.rag)]
    return conditions + [
        Condition(c, scores.aligned("retrieval_sensitivity", config=c)) for c in RETRIEVAL_SENSITIVITY_CONFIGS
    ]


def context_robustness(test: SplitOutcomes, scores: AnswerScores) -> list[Condition]:
    hotpot = test.dataset_mask(HOTPOT)
    partial = scores.aligned("partial_evidence")
    if not np.array_equal(~np.isnan(partial), hotpot):
        raise ValueError("partial-evidence answers must cover exactly the HotpotQA test questions")
    return [
        Condition("Canonical (pooled)", test.rag),
        Condition("2,000-char context", scores.aligned("context_2000")),
        Condition("HotpotQA canonical", test.rag, hotpot),
        Condition("HotpotQA partial evidence", partial, hotpot),
    ]


def ratio_sweep(test: SplitOutcomes, scores: AnswerScores) -> list[Condition]:
    return [
        Condition("1:0 (clean)", scores.aligned("clean", split="test")),
        Condition("1:1", scores.aligned("ratio_1to1")),
        Condition("1:2", scores.aligned("ratio_1to2")),
        Condition("1:5 (canonical)", test.rag),
    ]


TABLES: dict[str, Callable[[SplitOutcomes, AnswerScores], list[Condition]]] = {
    "retrieval_sensitivity": retrieval_sensitivity,
    "context_robustness": context_robustness,
    "ratio_sweep": ratio_sweep,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, choices=sorted(TABLES))
    parser.add_argument("--canonical-frame", default=str(canonical_frame_path()))
    parser.add_argument("--corpus", default=str(source_questions_path()), help="CSV with qid and gold_answers")
    parser.add_argument(
        "--router",
        action="append",
        default=None,
        help="NAME=STEM[@COLUMN] frozen router score pair (repeatable; default BeneRAG)",
    )
    parser.add_argument("--answers-root", default=None, help="directory with <protocol>/rag_answers.parquet")
    parser.add_argument("--out-dir", default=str(protocol_results_dir()))
    args = parser.parse_args()

    outcomes = frame_outcomes(args.canonical_frame)
    test = outcomes["test"]
    specs = args.router or [f"BeneRAG={score_stem(run_stem('benerag'))}"]
    sources: dict[str, ScoreSource] = {s.name: s for s in map(ScoreSource.parse, specs)}
    taus = frozen_thresholds(sources, outcomes["val"])
    answers = (
        protocol_answers_path
        if args.answers_root is None
        else (lambda p: f"{args.answers_root}/{p}/rag_answers.parquet")
    )
    conditions = TABLES[args.table](test, AnswerScores(test, read_gold(args.corpus), answers))
    routers = {name: (src.load("test", test.qids), taus[name]) for name, src in sources.items()}
    rows = frozen_condition_table(conditions, test, routers)
    hotpot = test.dataset_mask(HOTPOT)
    for row, cond in zip(rows, conditions, strict=True):
        row["HotpotQA_RAG_F1"] = float(np.asarray(cond.rag)[hotpot].mean())
    result = {"table": args.table, "taus": taus, "rows": rows, "always_llm_hotpotqa_f1": float(test.llm[hotpot].mean())}
    write_json(f"{args.out_dir}/{args.table}.json", result)
    lines = frozen_condition_markdown(args.table, rows, list(sources))
    lines += [
        "",
        "HotpotQA RAG F1: " + ", ".join(f"{r['condition']} {num(r['HotpotQA_RAG_F1'])}" for r in rows),
        f"Always LLM HotpotQA F1: {num(result['always_llm_hotpotqa_f1'])}",
    ]
    with open(f"{args.out_dir}/{args.table}.md", "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
