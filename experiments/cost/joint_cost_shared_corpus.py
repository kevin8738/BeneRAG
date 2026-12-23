"""Appendix G.5 joint quality-cost and offline-cost paragraphs, Eq. (G.1): shared-corpus quality, cost and break-even.

On the SQuAD shared-corpus test questions, compares the retrained BeneRAG router of Table 3 (threshold chosen on the
shared-corpus validation split by the rule of Appendix C.2) with Always RAG: F1, RR and output-token-equivalent cost,
the fixed observation cost H, the RAG generation cost G and the break-even charge c_eq. The no-retrieval branch is
the source generator's canonical samples (K=3 majority F1 from the frame); the retrieval branch is the shared-corpus
generation with the top-3 BM25 passages packed to 768 tokens with the Qwen2.5 tokenizer (Appendices G.5 and H.3).
The offline supervision cost is n_train x (H + G) over the shared-corpus training questions. With
``--canonical-cost-table`` (the Table 15 output) the canonical break-even charge of BeneRAG (K=3) is added.

Inputs:  --frame router frame (qid, dataset, split, llm_f1); --branches merged branch outputs (qid, question,
         llm_answers, gold_answers); --corpus shared-corpus directory (retrieval, passages, budget);
         --rag-answers shared-corpus retrieval answers (a sibling inputs.parquet checks the rebuilt contexts);
         --policy NAME=VAL_SCORES,TEST_SCORES (repeatable; default BeneRAG retrained on the shared corpus, seed 42)
Outputs: --out analysis.json, comparison.csv, tokens.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.cost import accounting, break_even
from benerag.cost.generator import GENERATOR_NAME, GENERATOR_REVISION, PACK_TOKENIZER_NAME, PACK_TOKENIZER_REVISION
from benerag.data.shared_corpus import BUDGET_TOP_K, budget_context, context_budget, load_passages, load_retrieval
from benerag.io import read_scores, read_table, sha256_file, write_json, write_jsonl, write_table
from benerag.paths import (
    canonical_frame_path,
    cost_dir,
    merged_branch_outputs_path,
    protocol_answers_path,
    run_stem,
    score_file,
    shared_corpus_dir,
)
from benerag.policy import rounded_threshold
from benerag.text import parse_gold_answers, token_f1

SHARED_DATASET = "squad_v1"
K = break_even.K_OBSERVATION


def default_policy() -> str:
    """Score files of BeneRAG retrained on the shared-corpus frame (``train_router.py --tag shared_corpus``)."""
    stem = run_stem("benerag", tag="shared_corpus")
    return f"BeneRAG={score_file(stem, 'val')},{score_file(stem, 'test')}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=Path, default=canonical_frame_path())
    ap.add_argument("--branches", type=Path, default=merged_branch_outputs_path())
    ap.add_argument("--corpus", type=Path, default=shared_corpus_dir())
    ap.add_argument(
        "--rag-answers",
        type=Path,
        default=protocol_answers_path("shared_corpus"),
        help="retrieval answers of the shared-corpus protocol (experiments/protocols/collect_rag_answers.py)",
    )
    ap.add_argument(
        "--policy",
        action="append",
        default=[],
        help="NAME=VAL_CSV,TEST_CSV (repeatable; default: BeneRAG retrained on the shared corpus, seed 42)",
    )
    ap.add_argument(
        "--canonical-cost-table",
        type=Path,
        default=cost_dir("token_accounting", "table15.csv"),
        help="table15.csv of experiments/cost/token_accounting.py (skipped when missing)",
    )
    ap.add_argument("--out", type=Path, default=cost_dir("joint_cost"))
    args = ap.parse_args()
    args.policy = args.policy or [default_policy()]
    return args


def load_rag_answers(path: Path) -> pd.DataFrame:
    """Retrieval answers indexed by qid, with the generated context when the inputs file is next to them."""
    rag = pd.read_parquet(path)
    inputs = path.parent / "inputs.parquet"
    if inputs.exists() and "key" in rag:
        rag = rag.merge(pd.read_parquet(inputs, columns=["key", "context"]), on="key", how="left")
    rag["qid"] = rag["qid"].astype(str)
    return rag.drop_duplicates("qid").set_index("qid")


def scored_frame(args: argparse.Namespace, rag: pd.DataFrame, golds: dict[str, list[str]]) -> pd.DataFrame:
    """Shared-corpus validation and test rows with both branch F1 values."""
    frame = read_table(args.frame, columns=["qid", "dataset", "split", "llm_f1"])
    frame = frame[frame["dataset"].eq(SHARED_DATASET)]
    frame = frame[frame["qid"].isin(rag.index) & frame["split"].isin(["val", "test"])].copy()
    frame["rag_f1"] = [float(token_f1(rag.loc[q, "answer"], golds[q])) for q in frame["qid"]]
    return frame


def token_rows(test: pd.DataFrame, source: pd.DataFrame, rag: pd.DataFrame, corpus: Path) -> pd.DataFrame:
    """Per-question token counts of the shared-corpus branch calls (generator tokens; contexts packed with the
    Qwen2.5 tokenizer, Appendix H.3), and whether each rebuilt context equals the generated one."""
    from transformers import AutoTokenizer

    counter = accounting.TokenCounter(AutoTokenizer.from_pretrained(GENERATOR_NAME, revision=GENERATOR_REVISION))
    pack = AutoTokenizer.from_pretrained(PACK_TOKENIZER_NAME, revision=PACK_TOKENIZER_REVISION, use_fast=True)
    retrieval, passages, budget = load_retrieval(corpus), load_passages(corpus), context_budget(corpus)
    rows = []
    for qid in test["qid"]:
        question, answers = str(source.loc[qid, "question"]), json.loads(source.loc[qid, "llm_answers"])
        ids = list(retrieval.loc[qid, "passage_ids"])[:BUDGET_TOP_K]
        context = budget_context(passages[ids].tolist(), pack, budget)[0]
        stored = rag.loc[qid, "context"] if "context" in rag else None
        record = accounting.question_tokens(counter, question, answers[:K], rag.loc[qid, "answer"], context)
        rows.append(
            {
                "qid": qid,
                "llm_in": record["llm_in"],
                "sample_out": [record[f"s{j}_out"] for j in (1, 2, 3)],
                "conf_in": record["conf_in"],
                "rag_in": record["rag_in"],
                "rag_out": record["rag_out"],
                "context_matches_generation": None if not isinstance(stored, str) else stored == context,
            }
        )
    return pd.DataFrame(rows)


def shared_components(tokens: pd.DataFrame) -> accounting.ComponentMeans:
    """Component means of the shared-corpus calls (K=3 samples, 8-token confidence bound)."""
    samples = np.array(tokens["sample_out"].tolist()).mean(axis=0).tolist()
    return accounting.ComponentMeans(
        llm_in=float(tokens["llm_in"].mean()),
        sample_out=tuple(samples),
        conf_in=float(tokens["conf_in"].mean()),
        conf_out=float(accounting.CONFIDENCE_OUTPUT_BOUND),
        rag_in=float(tokens["rag_in"].mean()),
        rag_out=float(tokens["rag_out"].mean()),
    )


def comparison_row(
    method: str, f1: float, rr: float, tokens_in: float, tokens_out: float, tau: float | None = None
) -> dict:
    return {
        "setting": "shared corpus",
        "method": method,
        "F1": f1,
        "RR": rr,
        "threshold": tau,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "gen_cost": accounting.generation_cost(tokens_in, tokens_out),
    }


def evaluate_policy(
    name: str, files: str, val: pd.DataFrame, test: pd.DataFrame, c: accounting.ComponentMeans
) -> tuple[dict, dict]:
    """Comparison row and break-even record (Eq. (G.1)) of one router."""
    val_path, test_path = files.split(",")
    val_scores, test_scores = read_scores(val_path, val["qid"]), read_scores(test_path, test["qid"])
    tau = rounded_threshold(val_scores, val["llm_f1"].to_numpy(float), val["rag_f1"].to_numpy(float))
    use = test_scores > tau
    rr, f1 = float(use.mean()), float(np.where(use, test["rag_f1"], test["llm_f1"]).mean())
    tokens_in, tokens_out = break_even.policy_tokens(c, rr, K)
    row = comparison_row(name, f1, rr, tokens_in, tokens_out, tau)
    result = break_even.BreakEven(row["gen_cost"], break_even.rag_generation_cost(c), rr)
    record = {
        "method": name,
        "tau": tau,
        "F1": f1,
        "RR": rr,
        "H_overhead": result.fixed_overhead,
        "G_rag_generation": result.cost_rag,
        "break_even_retrieval_cost": result.charge,
    }
    return row, record


def canonical_break_even(path: Path) -> dict:
    """Break-even charge of canonical BeneRAG (K=3) from the Table 15 rows (the canonical c_eq of Appendix G.5)."""
    table = pd.read_csv(path).set_index("method")
    benerag, rag = table.loc["BeneRAG (K=3)"], table.loc["Always RAG"]
    result = break_even.BreakEven(float(benerag["gen_cost"]), float(rag["gen_cost"]), float(benerag["rr"]))
    return {
        "method": "BeneRAG (K=3)",
        "rr": result.rr,
        "cost_policy": result.cost_policy,
        "cost_rag": result.cost_rag,
        "break_even_retrieval_cost": result.charge,
    }


def main() -> None:
    args = parse_args()
    source = (
        read_table(args.branches, columns=["qid", "question", "llm_answers", "gold_answers"], keep_default_na=False)
        .drop_duplicates("qid")
        .set_index("qid")
    )
    all_shared = read_table(args.frame, columns=["qid", "dataset", "split"])
    all_shared = all_shared[all_shared["dataset"].eq(SHARED_DATASET)]
    n_train = int(all_shared["split"].eq("train").sum())
    golds = {q: [str(g) for g in parse_gold_answers(source.loc[q, "gold_answers"])] for q in all_shared["qid"]}
    rag = load_rag_answers(args.rag_answers)
    frame = scored_frame(args, rag, golds)
    val = frame[frame["split"].eq("val")].reset_index(drop=True)
    test = frame[frame["split"].eq("test")].reset_index(drop=True)

    tokens = token_rows(test, source, rag, args.corpus)
    c = shared_components(tokens)
    rows = [comparison_row("Always RAG", float(test["rag_f1"].mean()), 1.0, c.rag_in, c.rag_out)]
    policies = []
    for spec in args.policy:
        name, files = spec.split("=", 1)
        row, record = evaluate_policy(name, files, val, test, c)
        rows.append(row)
        policies.append(record)

    h, g = break_even.observation_cost(c, K), break_even.rag_generation_cost(c)
    checked = tokens["context_matches_generation"].dropna()
    analysis = {
        "n": int(len(test)),
        "components": c.as_dict(),
        "policies": policies,
        "contexts_differing_from_generation": int((~checked.astype(bool)).sum()) if len(checked) else None,
        "offline_supervision": {
            "definition": "n_train(shared corpus) x (fixed observation cost H + Always RAG generation G), "
            "shared-corpus means, output-token-equivalent units",
            "n_train_shared_corpus": n_train,
            "H": h,
            "G": g,
            "total_output_token_equivalents": break_even.offline_supervision_cost(n_train, c, K),
        },
        "inputs": {
            "rag_answers": args.rag_answers.name,
            "rag_answers_sha256": sha256_file(args.rag_answers),
            "policies": [spec.split("=", 1)[0] for spec in args.policy],
        },
    }
    if args.canonical_cost_table and args.canonical_cost_table.exists():
        analysis["canonical_break_even"] = canonical_break_even(args.canonical_cost_table)
    write_json(args.out / "analysis.json", analysis)
    write_table(args.out / "comparison.csv", pd.DataFrame(rows))
    write_jsonl(args.out / "tokens.jsonl", tokens.to_dict("records"))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({k: analysis[k] for k in ("policies", "offline_supervision")}, indent=1))


if __name__ == "__main__":
    main()
