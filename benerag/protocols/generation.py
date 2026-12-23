"""Greedy Qwen3.5-9B retrieval answers for a protocol's inputs (Appendix A.1 context branch), chunked and resumable.

Prompt and decoding are those of the canonical retrieval branch (``benerag.generation.prompts`` /
``benerag.generation.settings``): system "Use the context. Answer with the shortest span that answers the question.
Do not explain.", user "Context:\\n{context}\\n\\nQuestion: {question}\\nAnswer:", chat template with thinking
disabled, greedy decoding, 64 new tokens, repetition penalty 1.05, stop at ``<|im_end|>`` or ``<|endoftext|>``,
fp16, answers stripped. Qwen3.5 ships no generation config, so these settings are passed explicitly.

Inputs are processed in chunks of 2,500 rows (``inputs.CHUNK_ROWS``); batches are aligned to the chunk start. Each
chunk is written to ``rag_c<chunk>_<worker>.jsonl`` with one fsync per batch and closed by a done marker that
carries the part's SHA-256, so an interrupted run resumes at the first uncommitted batch. The answers behind the
paper's tables use batch size 48 or 16, recorded per protocol in the registry
(``reference_batch_size``); greedy fp16 outputs can depend on the batch composition, so the same batch size is
needed to reproduce them.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from benerag.generation import hf
from benerag.generation.prompts import RAG_SYSTEM, RAG_USER, job_prompt, render_chat_prompt
from benerag.generation.settings import GENERATORS, RAG_DECODING, SEED_BASE, SOURCE_GENERATOR
from benerag.io import iter_jsonl, sha256_file, write_json
from benerag.protocols.inputs import chunk_rows, n_chunks

SOURCE = GENERATORS[SOURCE_GENERATOR]
MODEL_NAME, MODEL_REVISION = SOURCE.model, SOURCE.revision
CHAT_TEMPLATE_KWARGS = SOURCE.chat_template_kwargs
EOS_TOKENS = SOURCE.eos_tokens


def build_prompt(tokenizer: object, question: str, context: str) -> str:
    """Chat-templated prompt text (generation prompt appended, thinking disabled)."""
    return render_chat_prompt(tokenizer, *job_prompt("rag", question, context), CHAT_TEMPLATE_KWARGS)


def decoding_kwargs(tokenizer: object) -> tuple[list[int], dict[str, object]]:
    """Stop-token ids and the ``generate`` keyword arguments (greedy)."""
    eos_ids = [tokenizer.convert_tokens_to_ids(t) for t in EOS_TOKENS]
    return eos_ids, {**RAG_DECODING.generate_kwargs(), "eos_token_id": eos_ids, "pad_token_id": tokenizer.pad_token_id}


def load_tokenizer() -> object:
    """Generator tokenizer at the pinned Hub commit, left padding."""
    return hf.load_tokenizer(SOURCE, local_files_only=False)


def load_model(device: str) -> object:
    """fp16 generator in eval mode with deterministic kernels and TF32 disabled."""
    model = hf.load_model(SOURCE, device, local_files_only=False)
    hf.set_deterministic()
    return model


def generate_batch(tokenizer: object, model: object, prompts: Sequence[str], kwargs: dict[str, object],
                   eos_ids: Sequence[int]) -> tuple[list[str], list[bool]]:
    """Stripped answers of one batch and whether each one ran into the token limit."""
    import torch

    encoded = tokenizer(list(prompts), return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**encoded, **kwargs)
    new_tokens = output[:, encoded["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    eos = set(eos_ids)
    cut = [not any(int(t) in eos for t in row) for row in new_tokens.tolist()]
    return [t.strip() for t in texts], cut


def part_path(parts_dir: Path, chunk: int, worker: str) -> Path:
    """Answer file of one chunk."""
    return parts_dir / f"rag_c{chunk:03d}_{worker}.jsonl"


def done_path(parts_dir: Path, chunk: int, worker: str) -> Path:
    """Done marker of one chunk."""
    return parts_dir / f"done_c{chunk:03d}_{worker}.json"


def chunk_done(parts_dir: Path, chunk: int) -> bool:
    """Whether any worker finished the chunk."""
    return any(parts_dir.glob(f"done_c{chunk:03d}_*.json"))


def run_chunk(inputs: pd.DataFrame, chunk: int, parts_dir: Path, worker: str, tokenizer: object, model: object,
              batch_size: int, log: Callable[[str], None] = print) -> None:
    """Generate (or finish) one chunk and write its done marker."""
    import torch

    rows = chunk_rows(inputs, chunk)
    path = part_path(parts_dir, chunk, worker)
    path.parent.mkdir(parents=True, exist_ok=True)
    committed = {r["key"] for r in iter_jsonl(path)} if path.exists() else set()
    eos_ids, kwargs = decoding_kwargs(tokenizer)
    torch.manual_seed(SEED_BASE + chunk)
    with path.open("a", encoding="utf-8") as stream:
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start:start + batch_size]
            keys = set(batch["key"])
            if keys <= committed:
                continue
            if keys & committed:
                raise RuntimeError(f"chunk {chunk}: batch at {start} is partly committed in {path}")
            prompts = [build_prompt(tokenizer, q, c) for q, c in zip(batch["question"], batch["context"], strict=True)]
            answers, cut = generate_batch(tokenizer, model, prompts, kwargs, eos_ids)
            for i, row in enumerate(batch.itertuples(index=False)):
                record = {"key": row.key, "qid": row.qid, "answer": answers[i], "hit_max_new_tokens": bool(cut[i]),
                          "chunk": chunk, "batch_start": start, "batch_size": batch_size, "worker": worker}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    written = list(iter_jsonl(path))
    if len(written) != len(rows) or {r["key"] for r in written} != set(rows["key"]):
        raise RuntimeError(f"chunk {chunk}: {len(written)} answers for {len(rows)} inputs")
    write_json(done_path(parts_dir, chunk, worker), {
        "chunk": chunk, "worker": worker, "rows": len(rows), "batch_size": batch_size, "sha256": sha256_file(path),
        "empty_answers": sum(r["answer"] == "" for r in written),
        "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in written)})
    log(f"chunk {chunk}: {len(rows)} answers")


def generate_protocol(inputs: pd.DataFrame, parts_dir: Path, tokenizer: object, model: object, batch_size: int,
                      worker: str = "local", chunks: range | None = None,
                      log: Callable[[str], None] = print) -> None:
    """Generate every chunk of ``chunks`` (default all) that no worker has finished."""
    for chunk in chunks if chunks is not None else range(n_chunks(len(inputs))):
        if chunk_done(parts_dir, chunk):
            continue
        started = time.time()
        run_chunk(inputs, chunk, parts_dir, worker, tokenizer, model, batch_size, log)
        log(f"chunk {chunk} took {time.time() - started:.0f}s")


def generation_settings(tokenizer: object, batch_size: int, device: str) -> dict[str, object]:
    """Record of the decoding setup written next to the answers."""
    import torch
    import transformers

    eos_ids, kwargs = decoding_kwargs(tokenizer)
    return {"model": MODEL_NAME, "revision": MODEL_REVISION, "dtype": "float16", "device": device,
            "batch_size": batch_size, "generate_kwargs": kwargs, "eos_tokens": list(EOS_TOKENS),
            "eos_token_ids": eos_ids, "pad_token_id": tokenizer.pad_token_id,
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS, "padding_side": tokenizer.padding_side,
            "prompts": {"rag": [RAG_SYSTEM, RAG_USER]}, "seed_rule": "torch.manual_seed(42 + chunk) per chunk",
            "torch": torch.__version__, "transformers": transformers.__version__}
