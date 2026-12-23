"""Appendix F.2 (Table 12, Table F.1): repeated no-retrieval generation of the source generator (GPU).

Generates the 1,000 base test questions of Table 12 x 5 repetitions, then 500-question extension blocks until at
least 300 questions have a benefit label that varies across repetitions (3,500 questions in all). Each repetition
stores three samples, the greedy confidence on the first sample, the first-three majority answer and its F1. A pass
found incomplete on restart is regenerated.

Inputs:  canonical router frame (test questions, retrieval F1) and the source merged branch outputs (questions, gold)
Outputs: <data>/repeats/rep_gen.jsonl (one record per question and repetition) and blocks.json (per-block counts)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from benerag.generation import repeats as rp
from benerag.generation.confidence import parse_first_token
from benerag.generation.hf import (
    end_of_turn_ids,
    generate_texts,
    load_model,
    load_tokenizer,
    set_deterministic,
)
from benerag.generation.prompts import job_prompt, render_chat_prompt
from benerag.generation.records import final_answer, split_samples
from benerag.generation.settings import GENERATORS, SOURCE_GENERATOR
from benerag.io import iter_jsonl, read_table, write_json, write_jsonl
from benerag.paths import canonical_frame_path, merged_branch_outputs_path, repeats_dir
from benerag.text import parse_gold_answers, token_f1


class RepeatGenerator:
    """Source-generator no-retrieval samples and confidences for batches of questions."""

    def __init__(self, device: str):
        self.spec = GENERATORS[SOURCE_GENERATOR]
        self.tokenizer = load_tokenizer(self.spec)
        self.model = load_model(self.spec, device)
        set_deterministic()
        common = {
            "eos_token_id": end_of_turn_ids(self.spec, self.tokenizer, self.model),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        self.sampled = {**self.spec.decoding("llm", rp.K_SAMPLES).generate_kwargs(), **common}
        self.greedy = {**self.spec.decoding("conf").generate_kwargs(), **common}

    def prompts(self, job: str, questions: list[str], extra: list[object]) -> list[str]:
        return [
            render_chat_prompt(self.tokenizer, *job_prompt(job, q, e), self.spec.chat_template_kwargs)
            for q, e in zip(questions, extra, strict=True)
        ]

    def batch(self, questions: list[str]) -> tuple[list[list[str]], list[str]]:
        """(samples per question, confidence reply per question)."""
        texts = generate_texts(
            self.tokenizer, self.model, self.prompts("llm", questions, [None] * len(questions)), self.sampled
        )
        samples = split_samples(texts, len(questions), rp.K_SAMPLES)
        replies = generate_texts(
            self.tokenizer, self.model, self.prompts("conf", questions, [s[0] for s in samples]), self.greedy
        )
        return samples, replies


def run_pass(gen: RepeatGenerator, block: int, rep: int, qids: list[str], corpus: pd.DataFrame, out: Path) -> None:
    import torch

    torch.manual_seed(rp.pass_seed(block, rep))
    with out.open("a", encoding="utf-8") as stream:
        for start in range(0, len(qids), rp.BATCH_SIZE):
            batch = qids[start : start + rp.BATCH_SIZE]
            samples, replies = gen.batch([corpus.at[q, "question"] for q in batch])
            for qid, s, reply in zip(batch, samples, replies, strict=True):
                final = final_answer(s)
                record = {
                    "qid": qid,
                    "block": block,
                    "rep": rep,
                    "samples": s,
                    "conf_raw": reply.strip(),
                    "conf": parse_first_token(reply),
                    "final": final,
                    "llm_f1": float(token_f1(final, parse_gold_answers(corpus.at[qid, "gold_answers"]))),
                    "seed": rp.pass_seed(block, rep),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def complete_records(out: Path, plan: list[tuple[int, list[str]]]) -> list[dict]:
    """Records of complete passes (incomplete passes are removed from the file)."""
    records = list(iter_jsonl(out)) if out.exists() else []
    sizes = {b: len(q) for b, q in plan}
    counts: dict[tuple[int, int], int] = {}
    for r in records:
        counts[(r["block"], r["rep"])] = counts.get((r["block"], r["rep"]), 0) + 1
    kept = [r for r in records if counts[(r["block"], r["rep"])] == sizes[r["block"]]]
    if len(kept) != len(records):
        write_jsonl(out, kept)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", type=Path, default=canonical_frame_path())
    parser.add_argument("--merged", type=Path, default=merged_branch_outputs_path())
    parser.add_argument("--out-dir", type=Path, default=repeats_dir())
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    test = read_table(args.frame, columns=["qid", "split", "dataset", "rag_f1"])
    test = test[test["split"].eq("test")].reset_index(drop=True)
    corpus = (
        pd.read_csv(args.merged, keep_default_na=False, usecols=["qid", "question", "gold_answers"], dtype={"qid": str})
        .drop_duplicates("qid")
        .set_index("qid")
    )
    base = rp.base_questions(test)
    plan = rp.block_plan(base, rp.extension_order(test["qid"], base))
    rag_f1 = dict(zip(test["qid"], test["rag_f1"], strict=True))
    out = args.out_dir / "rep_gen.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = complete_records(out, plan)
    done = {(r["block"], r["rep"]) for r in records}
    gen, log, cumulative = RepeatGenerator(args.device), [], 0
    for block, qids in plan:
        for rep in range(rp.REPETITIONS):
            if (block, rep) not in done:
                run_pass(gen, block, rep, qids, corpus, out)
        varying = rp.label_varying([r for r in iter_jsonl(out) if r["block"] == block], qids, rag_f1)
        cumulative += varying
        log.append(
            {
                "block": block,
                "questions": len(qids),
                "label_varying": varying,
                "cumulative_label_varying": cumulative,
                "stop": rp.should_stop(block, cumulative),
            }
        )
        write_json(args.out_dir / "blocks.json", log)
        if rp.should_stop(block, cumulative):
            break


if __name__ == "__main__":
    main()
