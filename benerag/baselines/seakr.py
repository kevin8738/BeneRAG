"""SeaKR retrieval trigger, a protocol adaptation (Appendix D.3, SeaKR paragraph; Tables D.1, D.2, 15 and 16).

SeaKR retrieves when the generator's self-aware uncertainty is high. The adaptation keeps its question-only probe
prompt and its Gram log-determinant uncertainty, with a simplified estimate: three sampled 64-token probes
(temperature 0.8, top-p 0.95, top-k 20), the last-step hidden state at the middle hidden-state index
(``num_hidden_layers // 2``; for Qwen3.5-9B index 16, the output of decoder layer 15), the log-determinant of the Gram
matrix of the three L2-normalised states plus 1e-4 I, and the fixed threshold delta = -6.0 without retuning. Answers
come from the common fixed branches, not from SeaKR's own retrieval and re-ranking.

The probe runs one question at a time and seeds torch with ``42 + idx`` before each question (``idx`` = row of the
test input order), so the draws do not depend on sharding. Batching would pad shorter continuations, and the
last-step state of a padded sequence is a pad-token state, which biases the score.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from typing import Any

from benerag.baselines import generator as qwen
from benerag.baselines.generator import Messages
from benerag.generation.settings import SAMPLED_MAX_NEW_TOKENS, TEMPERATURE, TOP_P

K_SAMPLES = 3
MAX_NEW_TOKENS = SAMPLED_MAX_NEW_TOKENS
UNCERTAINTY_DELTA = -6.0
GRAM_EPS = 1e-4
NORM_EPS = 1e-8
EIGEN_FLOOR = 1e-10
NUM_TEST_SHARDS = 40

PROBE_SYSTEM = "Answer the question. If unsure, think briefly before answering."
PROBE_USER = "Question: {question}\nAnswer:"


def probe_messages(question: str) -> Messages:
    """SeaKR's uncertainty-probe prompt."""
    return qwen.chat_messages(PROBE_SYSTEM, PROBE_USER.format(question=question))


def middle_hidden_index(num_hidden_layers: int) -> int:
    """Hidden-state index of the probed state (index 0 is the embedding output)."""
    return num_hidden_layers // 2


def gram_logdet(hidden: Any, eps: float = GRAM_EPS) -> float:
    """SeaKR uncertainty (Appendix D.3): log-det of the Gram matrix of L2-normalised states (k x d) plus eps I."""
    import torch

    states = hidden.float()
    states = states / (states.norm(dim=-1, keepdim=True) + NORM_EPS)
    gram = states @ states.T
    gram = gram + eps * torch.eye(gram.shape[0])
    return float(torch.linalg.eigvalsh(gram).clamp(min=EIGEN_FLOOR).log().sum().item())


def probe_generate_kwargs(tokenizer: Any, eos_ids: Sequence[int]) -> dict[str, Any]:
    """Sampling settings of one probe call (k continuations with hidden states)."""
    kwargs = qwen.sampled_kwargs(tokenizer, eos_ids, MAX_NEW_TOKENS, TEMPERATURE, TOP_P)
    kwargs.update(num_return_sequences=K_SAMPLES, output_hidden_states=True, return_dict_in_generate=True)
    return kwargs


def text_config(config: Any) -> Any:
    """Text sub-configuration of a composite model configuration."""
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def generated_lengths(rows: Sequence[Sequence[int]], eos_ids: Iterable[int]) -> tuple[list[int], list[bool]]:
    """Generated tokens up to and including the first EOS, and whether each continuation hit the token cap."""
    eos = set(eos_ids)
    lengths = [next((i + 1 for i, token in enumerate(row) if token in eos), len(row)) for row in rows]
    capped = [not any(token in eos for token in row) for row in rows]
    return lengths, capped


class SeaKRProbe:
    """Question-only SeaKR probe on the source generator (batch size 1)."""

    def __init__(self, device: str, local_files_only: bool = False):
        import torch

        self.torch = torch
        self.device = device
        self.tokenizer = qwen.load_tokenizer(local_files_only)
        self.model = qwen.load_model(device, "float16", local_files_only)
        config = text_config(self.model.config)
        self.num_layers = int(config.num_hidden_layers)
        self.middle = middle_hidden_index(self.num_layers)
        self.eos_ids = qwen.eos_token_ids(self.tokenizer)
        self.kwargs = probe_generate_kwargs(self.tokenizer, self.eos_ids)

    def _synchronize(self) -> None:
        if str(self.device).startswith("cuda"):
            self.torch.cuda.synchronize()

    def _uncertainty(self, last_step: Sequence[Any]) -> float:
        if len(last_step) != self.num_layers + 1:
            raise RuntimeError(f"expected {self.num_layers + 1} hidden states per step, got {len(last_step)}")
        layer = last_step[self.middle]
        return gram_logdet(self.torch.stack([layer[j, 0, :].float().cpu() for j in range(K_SAMPLES)]))

    def run(self, question: str, seed: int) -> dict[str, Any]:
        """Probe one question with ``torch.manual_seed(seed)``; returns the uncertainty at the middle hidden state."""
        torch = self.torch
        prompt = qwen.render_chat(self.tokenizer, probe_messages(question))
        encoded = self.tokenizer([prompt], return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(seed)
        self._synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(**encoded, **self.kwargs)
        self._synchronize()
        elapsed = time.perf_counter() - start
        uncertainty = self._uncertainty(output.hidden_states[-1])
        sequences = output.sequences[:, encoded["input_ids"].shape[1] :]
        lengths, capped = generated_lengths(sequences.tolist(), self.eos_ids)
        samples = [text.strip() for text in self.tokenizer.batch_decode(sequences, skip_special_tokens=True)]
        return {
            "base_uncertainty": uncertainty,
            "n_steps": len(output.hidden_states),
            "prompt_tokens": int(encoded["attention_mask"].sum().item()),
            "gen_tokens": lengths,
            "hit_max": capped,
            "samples": samples,
            "elapsed_s": elapsed,
        }


def probe_record(qid: str, idx: int, dataset: str, result: dict[str, Any], shard: int, worker: str) -> dict:
    """JSONL record of one probed question (decision at the fixed delta)."""
    return {
        "qid": qid,
        "idx": int(idx),
        "dataset": dataset,
        "base_uncertainty": result["base_uncertainty"],
        "did_retrieve": int(result["base_uncertainty"] > UNCERTAINTY_DELTA),
        "n_steps": result["n_steps"],
        "prompt_tokens": result["prompt_tokens"],
        "gen_tokens": result["gen_tokens"],
        "hit_max": result["hit_max"],
        "samples": result["samples"],
        "elapsed_s": round(result["elapsed_s"], 4),
        "seed": qwen.SEED_BASE + int(idx),
        "shard": shard,
        "worker": worker,
    }


def parse_shards(spec: str, num_shards: int) -> list[int]:
    """Shard indices from 'all', '0-19' or '0,5,7'."""
    if spec == "all":
        return list(range(num_shards))
    shards: list[int] = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        shards += list(range(int(low), int(high or low) + 1))
    if len(set(shards)) != len(shards) or not all(0 <= s < num_shards for s in shards):
        raise ValueError(f"invalid shard spec {spec!r} for {num_shards} shards")
    return shards


def merge_probe_records(
    records_by_file: Sequence[Sequence[dict]], qids: Sequence[str], allow_identical_duplicates: bool = False
) -> tuple[list[dict], int]:
    """Probe records in the order of ``qids`` (first record per qid) and the number of duplicates dropped.

    Duplicates with a different uncertainty, any duplicate unless allowed, and missing qids raise.
    """
    merged: dict[str, dict] = {}
    duplicates = 0
    for records in records_by_file:
        for record in records:
            first = merged.setdefault(record["qid"], record)
            if first is record:
                continue
            duplicates += 1
            if first["base_uncertainty"] != record["base_uncertainty"]:
                raise ValueError(f"conflicting duplicate probe for qid {record['qid']}")
    if duplicates and not allow_identical_duplicates:
        raise ValueError(f"{duplicates} duplicate probe records")
    missing = [qid for qid in qids if qid not in merged]
    if missing:
        raise ValueError(f"{len(missing)} questions have no probe record (e.g. {missing[:3]})")
    return [merged[qid] for qid in qids], duplicates
