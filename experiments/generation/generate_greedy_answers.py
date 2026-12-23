"""Appendix A.4: greedy no-retrieval answers of the source generator on the canonical test questions (GPU).

Input of the greedy-answer substitution control. One answer per question with the canonical no-retrieval prompt and
greedy decoding (64 new tokens, repetition penalty 1.05, the retrieval-branch decoding of the source generator),
batches of 64 in frame order. Resumable: questions already in the output are skipped.

Inputs:  canonical router frame (test qids) and the source merged branch outputs (questions)
Outputs: JSONL rows {qid, answer} (default <data>/branches/greedy_no_retrieval_test.jsonl)

Example:
    python experiments/generation/generate_greedy_answers.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benerag.generation.hf import end_of_turn_ids, generate_texts, load_model, load_tokenizer, set_deterministic
from benerag.generation.prompts import job_prompt, render_chat_prompt
from benerag.generation.settings import GENERATORS, SOURCE_GENERATOR
from benerag.io import read_branch_outputs, read_jsonl
from benerag.paths import canonical_frame_path, greedy_answers_path, merged_branch_outputs_path
from benerag.router.frame import load_split

BATCH_SIZE = 64


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default=str(canonical_frame_path()))
    ap.add_argument("--merged", default=str(merged_branch_outputs_path()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(greedy_answers_path()))
    args = ap.parse_args()
    out = Path(args.out)
    done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
    qids = [q for q in load_split(args.frame, "test", ["qid"])["qid"] if q not in done]
    if not qids:
        return
    questions = read_branch_outputs(args.merged, qids, ("qid", "question")).set_index("qid")["question"]
    spec = GENERATORS[SOURCE_GENERATOR]
    tokenizer, model = load_tokenizer(spec), load_model(spec, args.device)
    set_deterministic()
    kwargs = {
        **spec.decoding("rag").generate_kwargs(),
        "eos_token_id": end_of_turn_ids(spec, tokenizer, model),
        "pad_token_id": tokenizer.pad_token_id,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(qids), BATCH_SIZE):
        batch = qids[start : start + BATCH_SIZE]
        prompts = [
            render_chat_prompt(tokenizer, *job_prompt("llm", questions[q]), spec.chat_template_kwargs) for q in batch
        ]
        texts = generate_texts(tokenizer, model, prompts, kwargs)
        with out.open("a", encoding="utf-8") as stream:
            for qid, text in zip(batch, texts, strict=True):
                stream.write(json.dumps({"qid": qid, "answer": text.strip()}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
