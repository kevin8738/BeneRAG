"""Appendix H.3: the shared-corpus context budget, the smallest token budget keeping 99% of the untruncated containment.

The top-3 retrieved passages of every validation question are joined and cut to each of the seven candidate budgets
(256-2,048 tokens), counted in tokens of the Qwen2.5 tokenizer at its pinned Hub commit (Appendix H.3); the chosen
budget is the smallest one whose validation answer containment is at least 99% of the untruncated containment (768
tokens). The test questions are measured at the chosen budget and untruncated (containment 0.652 for both; about
485-490 context tokens per query).

Inputs: <index-dir>/squad_questions_passage.parquet, retrieval_passage.parquet, corpus_units_passage.parquet.
Outputs: <index-dir>/context_budget_passage.json (containment and mean context tokens per budget, the chosen budget).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benerag.data import shared_corpus as sc
from benerag.io import write_json
from benerag.paths import shared_corpus_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, default=shared_corpus_dir())
    parser.add_argument("--retrieval", type=Path, help="default: <index-dir>/retrieval_passage.parquet")
    parser.add_argument("--out", type=Path, help="default: <index-dir>/context_budget_passage.json")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(sc.BUDGET_TOKENIZER, revision=sc.BUDGET_TOKENIZER_REVISION, use_fast=True)
    questions = pd.read_parquet(args.index_dir / sc.QUESTIONS_FILE)
    retrieval = pd.read_parquet(args.retrieval or args.index_dir / sc.RETRIEVAL_FILE)
    data = questions.merge(retrieval[["qid", "passage_ids"]], on="qid", validate="one_to_one")
    units = sc.load_passages(args.index_dir)
    val = sc.containment_table(data[data["split"].eq("val")], units, tokenizer)
    chosen, threshold = sc.choose_budget(val)
    test = sc.containment_table(data[data["split"].eq("test")], units, tokenizer, budgets=(chosen, None))
    write_json(
        args.out or args.index_dir / sc.BUDGET_FILE,
        {
            "model": sc.BUDGET_TOKENIZER,
            "revision": sc.BUDGET_TOKENIZER_REVISION,
            "unit": "passage",
            "budgets": {"val": val, "test": test},
            "selection_rule": "smallest budget with val containment >= 99% of none",
            "val_threshold": threshold,
            "chosen_budget": chosen,
        },
    )
    print(f"chosen budget {chosen}")


if __name__ == "__main__":
    main()
