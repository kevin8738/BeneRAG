"""Appendix A.4: greedy-answer substitution control with the router decisions fixed.

One greedy no-retrieval answer per canonical test question (JSONL rows {qid, answer}, generated with the canonical
no-retrieval prompt and greedy decoding) replaces the majority-of-three answer. Reports the benefit-label change rate,
the correlation of the two benefit margins and the F1 of seed-42 BeneRAG (decisions fixed at its validation tau),
Always RAG and Always LLM.

Reads:  the router frame, the score files benerag_s42, the merged branch outputs (gold aliases) and the greedy
        answers (--greedy, default data/branches/greedy_no_retrieval_test.jsonl).
Writes: <out-dir>/greedy_substitution.{json,md}.

Example:
    python experiments/evaluation/greedy_substitution.py
"""

from __future__ import annotations

import argparse

from benerag.analysis.decisions import frozen_decisions
from benerag.analysis.normalization import greedy_substitution
from benerag.analysis.reporting import write_result
from benerag.analysis.sources import add_input_arguments, registry_from_args
from benerag.io import read_branch_outputs, read_jsonl
from benerag.paths import evaluation_dir, greedy_answers_path, merged_branch_outputs_path
from benerag.router.frame import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(ap)
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--greedy", default=str(greedy_answers_path()))
    ap.add_argument("--out-dir", default=str(evaluation_dir()))
    args = ap.parse_args()
    val, test = load_split(args.frame, "val"), load_split(args.frame, "test")
    greedy = {str(r["qid"]): r["answer"] for r in read_jsonl(args.greedy)}
    missing = set(test["qid"]) - set(greedy)
    if missing:
        raise SystemExit(f"greedy answers miss {len(missing)} test questions")
    use, tau = frozen_decisions(registry_from_args(args), val, test)
    gold = read_branch_outputs(args.merged, test["qid"], ("qid", "gold_answers"))["gold_answers"]
    result = greedy_substitution(test, list(gold), greedy, use)
    lines = [
        f"Label change rate {result['label_change_rate']}, Pearson r {result['pearson_benefit']}; F1 BeneRAG "
        f"{result['f1_benerag']} (tau {tau}), Always RAG {result['f1_always_rag']}, Always LLM "
        f"{result['f1_always_llm']}."
    ]
    write_result(args.out_dir, "greedy_substitution", {"tau": tau, **result}, "Greedy-answer substitution", lines)


if __name__ == "__main__":
    main()
