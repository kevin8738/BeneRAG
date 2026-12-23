"""Table 15 and the Appendix G.5 text after it: token-based generation accounting on the canonical test questions.

Counts the prompt and output tokens of every canonical branch call with the generator's tokenizer and chat template
(thinking disabled), averages them over the test questions and combines the means with each method's retrieval rate.

Inputs:  --branches merged branch outputs (qid, question, llm_answers, rag_answer); --frame router frame (its test
         rows are the accounted questions); --contexts retrieval contexts JSONL (cut to 700 characters as in
         generation); --rates retrieval_rates.json of retrieval_rates.py; --seakr-probes seakr_probes_test.jsonl
         (prompt_tokens, gen_tokens, hit_max); --rowen-overhead rowen_token_overhead.json of
         experiments/baselines/rowen_token_overhead.py; --tokens per_question_tokens.csv of this script (skips
         tokenization)
Outputs: --out per_question_tokens.csv, components.json, table15.csv, table15.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benerag.cost import accounting
from benerag.cost.generator import GENERATOR_NAME, GENERATOR_REVISION, think_block_tokens
from benerag.io import iter_jsonl, read_json, read_table, write_json, write_table
from benerag.paths import (
    baselines_dir,
    canonical_frame_path,
    cost_dir,
    distractor_contexts_path,
    merged_branch_outputs_path,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branches", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--contexts", type=Path, default=distractor_contexts_path())
    ap.add_argument(
        "--rates",
        type=Path,
        default=cost_dir("retrieval_rates.json"),
        help="JSON {method: RR} (experiments/cost/retrieval_rates.py)",
    )
    ap.add_argument("--seakr-probes", type=Path, default=baselines_dir("seakr", "seakr_probes_test.jsonl"))
    ap.add_argument(
        "--rowen-overhead",
        type=Path,
        default=baselines_dir("rowen", "rowen_token_overhead.json"),
        help="Rowen-CL tokens per question (experiments/baselines/rowen_token_overhead.py)",
    )
    ap.add_argument("--tokens", type=Path, help="reuse a per-question token CSV instead of tokenizing")
    ap.add_argument("--out", type=Path, default=cost_dir("token_accounting"))
    return ap.parse_args()


def test_questions(branches: Path, frame: Path) -> pd.DataFrame:
    """Test questions in frame order with their no-retrieval samples and RAG answer."""
    split = read_table(frame, columns=["qid", "split"])
    test_qids = split.loc[split["split"].eq("test"), "qid"]
    rows = read_table(branches, columns=["qid", "question", "llm_answers", "rag_answer"], keep_default_na=False)
    rows = rows.drop_duplicates("qid").set_index("qid").loc[test_qids].reset_index()
    rows["samples"] = [json.loads(value) if value else [] for value in rows["llm_answers"]]
    return rows


def load_contexts(path: Path, qids: set[str]) -> dict[str, str]:
    """Retrieval context per qid, truncated as in generation."""
    return {str(r["qid"]): r["context"][: accounting.CONTEXT_CHARS] for r in iter_jsonl(path) if str(r["qid"]) in qids}


def count_tokens(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    """Per-question token table and tokenizer metadata."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_NAME, revision=GENERATOR_REVISION, use_fast=True)
    meta = {"tokenizer": f"{GENERATOR_NAME}@{GENERATOR_REVISION}", "think_block_tokens": think_block_tokens(tokenizer)}
    if args.tokens:
        return read_table(args.tokens), meta
    rows = test_questions(args.branches, args.frame)
    contexts = load_contexts(args.contexts, set(rows["qid"]))
    if len(contexts) != len(rows):
        raise SystemExit(f"{args.contexts}: contexts for {len(contexts)} of {len(rows)} test questions")
    return accounting.per_question_tokens(accounting.TokenCounter(tokenizer), rows, contexts), meta


def main() -> None:
    args = parse_args()
    tokens, meta = count_tokens(args)
    components = accounting.ComponentMeans.from_tokens(tokens)
    probes = accounting.seakr_probe_tokens(iter_jsonl(args.seakr_probes))
    rowen = accounting.rowen_overhead(read_json(args.rowen_overhead))
    overheads = {"SeaKR": (probes.prompt_input, probes.generated_without_stop), "Rowen": rowen}
    rates = {name: float(value) for name, value in read_json(args.rates).items()}
    table = accounting.cost_table(components, rates, overheads)

    write_table(args.out / "per_question_tokens.csv", tokens)
    write_table(args.out / "table15.csv", table)
    write_json(
        args.out / "components.json",
        {
            "components": components.as_dict(),
            "input_weight": accounting.INPUT_WEIGHT,
            "n_test": int(len(tokens)),
            "seakr_probe_tokens": vars(probes),
            "rowen_overhead": dict(zip(("input_tokens", "output_tokens"), rowen, strict=True)),
            "retrieval_rates": rates,
            **meta,
        },
    )
    markdown = accounting.markdown_table(table)
    (args.out / "table15.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
