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

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from benerag.generation import hf
from benerag.generation.prompts import RAG_SYSTEM, RAG_USER, job_prompt, render_chat_prompt
from benerag.generation.settings import GENERATORS, RAG_DECODING, SEED_BASE, SOURCE_GENERATOR
from benerag.io import iter_jsonl, read_json, sha256_file, write_json
from benerag.protocols.inputs import CHUNK_ROWS, chunk_rows, n_chunks

if TYPE_CHECKING:
    import torch
    from transformers import BatchEncoding

    from benerag.generation.prompts import Messages


class Tokenizer(Protocol):
    pad_token_id: int
    padding_side: str

    def apply_chat_template(self, messages: Messages, /, **kwargs: object) -> str: ...
    def convert_tokens_to_ids(self, token: str, /) -> int: ...
    def __call__(self, prompts: list[str], /, *, return_tensors: str, padding: bool) -> BatchEncoding: ...
    def batch_decode(self, tokens: torch.Tensor, /, *, skip_special_tokens: bool) -> list[str]: ...


class Generator(Protocol):
    @property
    def device(self) -> str | torch.device: ...

    def generate(self, **kwargs: object) -> torch.Tensor: ...


SOURCE = GENERATORS[SOURCE_GENERATOR]
MODEL_NAME, MODEL_REVISION = SOURCE.model, SOURCE.revision
CHAT_TEMPLATE_KWARGS = SOURCE.chat_template_kwargs
if SOURCE.eos_tokens is None:
    raise ValueError("The source protocol requires explicit end-of-turn tokens.")
EOS_TOKENS = SOURCE.eos_tokens


def build_prompt(tokenizer: Tokenizer, question: str, context: str) -> str:
    """Chat-templated prompt text (generation prompt appended, thinking disabled)."""
    return render_chat_prompt(tokenizer, *job_prompt("rag", question, context), CHAT_TEMPLATE_KWARGS)


def decoding_kwargs(tokenizer: Tokenizer) -> tuple[list[int], dict[str, object]]:
    """Stop-token ids and the ``generate`` keyword arguments (greedy)."""
    eos_ids = [tokenizer.convert_tokens_to_ids(t) for t in EOS_TOKENS]
    return eos_ids, {**RAG_DECODING.generate_kwargs(), "eos_token_id": eos_ids, "pad_token_id": tokenizer.pad_token_id}


def load_tokenizer() -> Tokenizer:
    """Generator tokenizer at the pinned Hub commit, left padding."""
    return hf.load_tokenizer(SOURCE, local_files_only=False)


def load_model(device: str) -> Generator:
    """fp16 generator in eval mode with deterministic kernels and TF32 disabled."""
    model = hf.load_model(SOURCE, device, local_files_only=False)
    hf.set_deterministic()
    return model


def generate_batch(
    tokenizer: Tokenizer, model: Generator, prompts: Sequence[str], kwargs: dict[str, object], eos_ids: Sequence[int]
) -> tuple[list[str], list[bool]]:
    """Stripped answers of one batch and whether each one ran into the token limit."""
    import torch

    encoded = tokenizer(list(prompts), return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**encoded, **kwargs)
    new_tokens = output[:, encoded["input_ids"].shape[1] :]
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


def run_spec(inputs: pd.DataFrame) -> dict:
    """Settings verifiable on CPU, including the exact ordered questions and contexts."""
    digest = hashlib.sha256()
    for chunk in range(n_chunks(len(inputs))):
        rows = chunk_rows(inputs, chunk)
        encoded = rows.to_json(orient="split", index=False, force_ascii=False)
        if encoded is None:
            raise ValueError("Cannot record the protocol inputs.")
        digest.update(encoded.encode())
    return {
        "inputs_sha256": digest.hexdigest(),
        "chunk_rows": CHUNK_ROWS,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "dtype": "float16",
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "eos_tokens": list(EOS_TOKENS),
        "prompts": {"rag": [RAG_SYSTEM, RAG_USER]},
        "seed_rule": f"torch.manual_seed({SEED_BASE} + chunk) per chunk",
        "decoding": RAG_DECODING.generate_kwargs(),
    }


def checked_part(parts_dir: Path, marker: dict) -> Path:
    """Locate a completed answer file and verify that it has not changed."""
    path = part_path(parts_dir, marker["chunk"], marker["worker"])
    if not path.is_file() or sha256_file(path) != marker["sha256"]:
        raise ValueError(f"{path.name}: content differs from its done marker")
    return path


def check_run(parts_dir: Path, spec: dict, settings: dict | None = None) -> None:
    """Require one generation recipe across workers, including incomplete parts."""
    expected = settings
    hashes = {}
    for path in sorted(parts_dir.glob("generation_settings_*.json")):
        stored = read_json(path)
        stored.pop("device", None)
        if expected is None:
            expected = stored
        if stored != expected or any(stored.get(k) != v for k, v in spec.items()):
            raise ValueError(f"{path}: inputs or generation settings changed. Use a new parts directory.")
        worker = path.stem.removeprefix("generation_settings_")
        hashes[worker] = sha256_file(path)
    for part in parts_dir.glob("rag_c*_*.jsonl"):
        if part.stem.split("_", 2)[2] not in hashes:
            raise ValueError(f"{part}: missing generation settings. Use a new parts directory.")
    for path in parts_dir.glob("done_c*_*.json"):
        marker = read_json(path)
        worker = marker.get("worker")
        if (
            worker not in hashes
            or marker.get("settings_sha256") != hashes[worker]
            or path != done_path(parts_dir, marker["chunk"], worker)
        ):
            raise ValueError(f"{path}: incompatible generation settings. Use a new parts directory.")
        if settings is not None:
            checked_part(parts_dir, marker)


def _run_chunk(
    inputs: pd.DataFrame,
    chunk: int,
    parts_dir: Path,
    worker: str,
    tokenizer: Tokenizer,
    model: Generator,
    batch_size: int,
    settings_sha256: str,
    log: Callable[[str], None] = print,
) -> None:
    """Generate (or finish) one chunk and write its done marker."""
    import torch

    rows = chunk_rows(inputs, chunk)
    path = part_path(parts_dir, chunk, worker)
    path.parent.mkdir(parents=True, exist_ok=True)
    committed = set()
    expected = set(rows["key"])
    if path.exists():
        for record in iter_jsonl(path):
            if record.get("settings_sha256") != settings_sha256:
                raise ValueError(f"{path}: partial answers belong to different settings")
            if record["key"] not in expected or record["key"] in committed:
                raise ValueError(f"{path}: invalid or duplicate partial answer key")
            committed.add(record["key"])
    eos_ids, kwargs = decoding_kwargs(tokenizer)
    torch.manual_seed(SEED_BASE + chunk)
    with path.open("a", encoding="utf-8") as stream:
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start : start + batch_size]
            keys = set(batch["key"])
            if keys <= committed:
                continue
            if keys & committed:
                raise RuntimeError(f"chunk {chunk}: batch at {start} is partly committed in {path}")
            prompts = [build_prompt(tokenizer, q, c) for q, c in zip(batch["question"], batch["context"], strict=True)]
            answers, cut = generate_batch(tokenizer, model, prompts, kwargs, eos_ids)
            for i, row in enumerate(batch.itertuples(index=False)):
                record = {
                    "settings_sha256": settings_sha256,
                    "key": row.key,
                    "qid": row.qid,
                    "answer": answers[i],
                    "hit_max_new_tokens": bool(cut[i]),
                    "chunk": chunk,
                    "batch_start": start,
                    "batch_size": batch_size,
                    "worker": worker,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    written = list(iter_jsonl(path))
    if len(written) != len(rows) or {r["key"] for r in written} != expected:
        raise RuntimeError(f"chunk {chunk}: {len(written)} answers for {len(rows)} inputs")
    write_json(
        done_path(parts_dir, chunk, worker),
        {
            "settings_sha256": settings_sha256,
            "chunk": chunk,
            "worker": worker,
            "rows": len(rows),
            "batch_size": batch_size,
            "sha256": sha256_file(path),
            "empty_answers": sum(r["answer"] == "" for r in written),
            "hit_max_new_tokens": sum(r["hit_max_new_tokens"] for r in written),
        },
    )
    log(f"chunk {chunk}: {len(rows)} answers")


def generate_protocol(
    inputs: pd.DataFrame,
    parts_dir: Path,
    tokenizer: Tokenizer,
    model: Generator,
    batch_size: int,
    worker: str = "local",
    chunks: range | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Generate every chunk of ``chunks`` (default all) that no worker has finished."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    spec = run_spec(inputs)
    settings = {**spec, **generation_settings(tokenizer, batch_size)}
    check_run(parts_dir, spec, settings)
    settings_path = parts_dir / f"generation_settings_{worker}.json"
    if not settings_path.exists():
        write_json(settings_path, {**settings, "device": str(getattr(model, "device", "unknown"))})
    settings_sha256 = sha256_file(settings_path)
    for chunk in chunks if chunks is not None else range(n_chunks(len(inputs))):
        if chunk_done(parts_dir, chunk):
            continue
        started = time.time()
        _run_chunk(inputs, chunk, parts_dir, worker, tokenizer, model, batch_size, settings_sha256, log)
        log(f"chunk {chunk} took {time.time() - started:.0f}s")


def generation_settings(tokenizer: Tokenizer, batch_size: int) -> dict[str, object]:
    """Record of the decoding setup written next to the answers."""
    import torch
    import transformers

    eos_ids, kwargs = decoding_kwargs(tokenizer)
    return {
        "batch_size": batch_size,
        "generate_kwargs": kwargs,
        "eos_token_ids": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
        "padding_side": tokenizer.padding_side,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
