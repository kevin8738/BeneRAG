"""Local (Hugging Face) generation of the three jobs of Appendix A.1: batching, seeding units and local sharding.

Rows are split into seeding units (``chunk``: fixed 2,500-row chunks seeded ``42 + chunk``; ``process``: all rows of
the shard seeded once). A shard ``i/n`` takes the chunks with ``chunk % n == i`` (chunk seeding) or the rows with
``row index % n == i`` (process seeding). Under chunk seeding every chunk draws the same random stream however the
work is sharded (on the same hardware and batch size). A unit is written batch by batch; a unit found incomplete on
restart is removed and regenerated from its seed, so resuming never changes the random stream.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from benerag.generation.prompts import PROMPT_TEMPLATES, job_prompt, render_chat_prompt
from benerag.generation.records import bind_generation, completed_qids, job_records, require_first_samples
from benerag.generation.settings import CHUNK_ROWS, CUBLAS_WORKSPACE_CONFIG, SEED_BASE, TARGET_SEED, GeneratorSpec
from benerag.io import iter_jsonl, write_jsonl

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class Shard:
    """Shard ``index`` of ``count`` (``0/1`` = everything)."""

    index: int = 0
    count: int = 1

    @classmethod
    def parse(cls, text: str) -> Shard:
        """``"i/n"`` -> Shard(i, n)."""
        index, count = (int(x) for x in text.split("/"))
        if not 0 <= index < count:
            raise ValueError(f"invalid shard {text!r}")
        return cls(index, count)

    @property
    def tag(self) -> str:
        """File-name tag of the shard."""
        return "all" if self.count == 1 else f"s{self.index}of{self.count}"


@dataclass(frozen=True)
class Unit:
    """Rows generated under one seed (``chunk`` is None for process-seeded units)."""

    rows: pd.DataFrame
    seed: int
    chunk: int | None


def seeding_units(
    rows: pd.DataFrame, seeding: str, shard: Shard, seed: int = TARGET_SEED, chunk_rows: int = CHUNK_ROWS
) -> list[Unit]:
    """Units of this shard under the generator's seeding rule."""
    if seeding == "chunk":
        n_chunks = (len(rows) + chunk_rows - 1) // chunk_rows
        return [
            Unit(rows.iloc[c * chunk_rows : (c + 1) * chunk_rows].reset_index(drop=True), SEED_BASE + c, c)
            for c in range(n_chunks)
            if c % shard.count == shard.index
        ]
    picked = rows.iloc[[i for i in range(len(rows)) if i % shard.count == shard.index]].reset_index(drop=True)
    return [Unit(picked, seed, None)]


def batches(frame: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    """Consecutive row batches."""
    for start in range(0, len(frame), size):
        yield frame.iloc[start : start + size]


def set_deterministic() -> None:
    """Deterministic kernels and no TF32; sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` unless already set."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_tokenizer(spec: GeneratorSpec, model_path: str | None = None, local_files_only: bool = True):
    """Left-padding tokenizer at the registry revision (pad falls back to eos)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path or spec.model,
        revision=None if model_path else spec.revision,
        use_fast=True,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=local_files_only,
    )
    if tokenizer is None:
        raise ValueError(f"Cannot load tokenizer for {spec.model}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    spec: GeneratorSpec,
    device: str,
    model_path: str | None = None,
    local_files_only: bool = True,
    dtype: str = "float16",
):
    """Causal LM (float16 by default) at the registry revision, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path or spec.model,
        revision=None if model_path else spec.revision,
        torch_dtype=getattr(torch, dtype),
        trust_remote_code=spec.trust_remote_code,
        local_files_only=local_files_only,
    )
    return model.to(device).eval()


def end_of_turn_ids(spec: GeneratorSpec, tokenizer, model) -> list[int]:
    """Stop-token ids: the registry's tokens, else the model's own generation-config eos list."""
    if spec.eos_tokens:
        return [tokenizer.convert_tokens_to_ids(t) for t in spec.eos_tokens]
    eos = model.generation_config.eos_token_id
    return list(eos) if isinstance(eos, list | tuple) else [eos]


def generate_texts(tokenizer, model, prompts: Sequence[str], kwargs: Mapping[str, object]) -> list[str]:
    """Decoded new tokens of every returned sequence (special tokens skipped)."""
    import torch

    encoded = tokenizer(list(prompts), return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**encoded, **kwargs)
    return tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)


@dataclass
class JobRunner:
    """Runs one job of one generator over input rows and appends records to a JSONL file."""

    spec: GeneratorSpec
    job: str
    tokenizer: PreTrainedTokenizerBase
    model: object
    batch_size: int
    k: int
    parse: Callable[[object], float] | None = None
    model_path: str | None = None

    def __post_init__(self) -> None:
        self.eos_ids = end_of_turn_ids(self.spec, self.tokenizer, self.model)
        self.kwargs = {
            **self.spec.decoding(self.job, self.k).generate_kwargs(),
            "eos_token_id": self.eos_ids,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

    def prompts(self, batch: pd.DataFrame, extra: Sequence[object]) -> list[str]:
        """Chat prompts of a batch (``extra`` = first samples for conf, contexts for rag)."""
        return [
            render_chat_prompt(self.tokenizer, *job_prompt(self.job, q, e), self.spec.chat_template_kwargs)
            for q, e in zip(batch["question"], extra, strict=True)
        ]

    def batch_records(self, batch: pd.DataFrame, extra: Sequence[object]) -> list[dict]:
        """Generate one batch and build its records."""
        texts = generate_texts(self.tokenizer, self.model, self.prompts(batch, extra), self.kwargs)
        return job_records(self.job, batch["qid"].tolist(), texts, self.k, self.parse)

    def run_unit(self, unit: Unit, extra: Mapping[str, object], out_path: Path) -> None:
        """Generate a unit from its seed and append its records batch by batch."""
        import torch

        torch.manual_seed(unit.seed)
        with out_path.open("a", encoding="utf-8") as stream:
            for batch in batches(unit.rows, self.batch_size):
                batch_extra = [extra.get(q) for q in batch["qid"]]
                for record in self.batch_records(batch, batch_extra):
                    record.update({"chunk": unit.chunk, "batch_size": self.batch_size})
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

    def settings(self, device: str, seeding: str, shard: Shard) -> dict:
        """Settings record of this job (written next to the outputs)."""
        import torch
        import transformers

        return {
            "model": self.spec.model,
            "revision": self.spec.revision,
            "dtype": "float16",
            "device": device,
            "model_path": str(Path(self.model_path).resolve()) if self.model_path else None,
            "batch_size": self.batch_size,
            "job": self.job,
            "generate_kwargs": self.kwargs,
            "eos_tokens": self.tokenizer.convert_ids_to_tokens(self.eos_ids),
            "pad_token": self.tokenizer.pad_token,
            "chat_template_kwargs": self.spec.chat_template_kwargs,
            "padding_side": self.tokenizer.padding_side,
            "prompt": list(PROMPT_TEMPLATES[self.job]),
            "samples_per_question": self.k if self.job == "llm" else 1,
            "seeding": seeding,
            "shard": f"{shard.index}/{shard.count}",
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        }


def read_inputs(path: str | Path) -> pd.DataFrame:
    """Generator inputs (``qid``, ``question`` and, for rag, ``context``) from a parquet or JSONL file."""
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.DataFrame(list(iter_jsonl(path)))
    frame["qid"] = frame["qid"].astype(str)
    return frame


def first_samples(paths: Sequence[Path]) -> dict[str, str]:
    """qid -> first sampled answer from no-retrieval output files (the confidence prompt's answer)."""
    return {str(r["qid"]): r["samples"][0] for path in paths for r in iter_jsonl(path)}


def drop_incomplete_units(path: Path, units: Sequence[Unit]) -> list[Unit]:
    """Units still to generate; rows of partially written units are removed from the output file."""
    done = completed_qids(path, {q for unit in units for q in unit.rows["qid"]})
    todo = [u for u in units if not set(u.rows["qid"]) <= done]
    retry = {q for u in todo for q in u.rows["qid"]}
    if done & retry:
        # Preserve complete units even if rewriting an interrupted file fails.
        with TemporaryDirectory(dir=path.parent) as tmp:
            keep = (r for r in iter_jsonl(path) if str(r["qid"]) not in retry)
            write_jsonl(Path(tmp) / path.name, keep).replace(path)
    return todo


def run_job(
    runner: JobRunner,
    rows: pd.DataFrame,
    extra: Mapping[str, object],
    out_path: Path,
    device: str,
    seeding: str,
    shard: Shard,
    seed: int = TARGET_SEED,
) -> None:
    """Generate every unit of the shard that is not complete in ``out_path``; write the settings JSON."""
    units = seeding_units(rows, seeding, shard, seed)
    if runner.job == "conf":
        require_first_samples((q for u in units for q in u.rows["qid"]), extra)
    inputs = (
        (qid, question, extra.get(qid), unit.seed)
        for unit in units
        for qid, question in zip(unit.rows["qid"], unit.rows["question"], strict=True)
    )
    bind_generation(out_path, runner.settings(device, seeding, shard), inputs)
    for unit in drop_incomplete_units(out_path, units):
        runner.run_unit(unit, extra, out_path)


def merge_outputs(paths: Sequence[Path], qids: Sequence[str]) -> list[dict]:
    """Records of several shard files in the given qid order; raises on duplicates or gaps."""
    records: dict[str, dict] = {}
    for path in paths:
        for record in iter_jsonl(path):
            qid = str(record["qid"])
            if qid in records:
                raise ValueError(f"duplicate qid {qid} in {path.name}")
            records[qid] = record
    missing = [q for q in qids if q not in records]
    if missing or len(records) != len(qids):
        raise ValueError(f"{len(missing)} qids missing, {len(records) - len(qids) + len(missing)} foreign")
    return [records[q] for q in qids]
