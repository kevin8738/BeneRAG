"""Source generator Qwen3.5-9B used by SeaKR, Rowen and the information-need prompts (Appendices A.1, D.3 and D.4).

Model, pinned Hub commit, prompts and decoding values come from ``benerag.generation``: Qwen3.5-9B ships no
``generation_config.json``, so every call passes top-k 20 (sampled calls) and repetition penalty 1.05, EOS
``<|im_end|>`` and ``<|endoftext|>`` and pad ``<|endoftext|>`` explicitly; the chat template is rendered with thinking
disabled, the weights are float16 and the kernels deterministic (Appendix A.1).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from benerag.generation import hf
from benerag.generation.prompts import Messages, chat_messages, render_messages
from benerag.generation.settings import (
    CUBLAS_WORKSPACE_CONFIG,
    GENERATORS,
    QWEN3_EOS,
    QWEN35_EOS_IDS,
    REPETITION_PENALTY,
    SEED_BASE,
    SOURCE_GENERATOR,
    TOP_K,
)

SOURCE = GENERATORS[SOURCE_GENERATOR]

__all__ = [
    "Messages",
    "SEED_BASE",
    "chat_messages",
    "eos_token_ids",
    "generate_texts",
    "greedy_kwargs",
    "load_model",
    "load_tokenizer",
    "render_chat",
    "sampled_kwargs",
]


def load_tokenizer(local_files_only: bool = False) -> Any:
    """Source-generator tokenizer at the pinned Hub commit with left padding (pad = EOS when unset)."""
    return hf.load_tokenizer(SOURCE, local_files_only=local_files_only)


def load_model(device: str, dtype: str = "float16", local_files_only: bool = False) -> Any:
    """Source-generator causal LM at the pinned Hub commit, in eval mode, with deterministic kernels enabled."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    model = hf.load_model(SOURCE, device, local_files_only=local_files_only, dtype=dtype)
    hf.set_deterministic()
    return model


def eos_token_ids(tokenizer: Any) -> list[int]:
    """Ids of the two EOS tokens; raises if the tokenizer does not map them to the expected ids."""
    ids = [tokenizer.convert_tokens_to_ids(token) for token in QWEN3_EOS]
    if tuple(ids) != QWEN35_EOS_IDS:
        raise ValueError(f"unexpected EOS ids {ids}, expected {list(QWEN35_EOS_IDS)}")
    return ids


def render_chat(tokenizer: Any, messages: Messages) -> str:
    """Chat-template prompt with the generation prompt appended and thinking disabled."""
    return render_messages(tokenizer, messages, SOURCE.chat_template_kwargs)


def greedy_kwargs(tokenizer: Any, eos_ids: Sequence[int], max_new_tokens: int) -> dict[str, Any]:
    """Greedy decoding settings."""
    return dict(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        repetition_penalty=REPETITION_PENALTY,
        eos_token_id=list(eos_ids),
        pad_token_id=tokenizer.pad_token_id,
    )


def sampled_kwargs(
    tokenizer: Any, eos_ids: Sequence[int], max_new_tokens: int, temperature: float, top_p: float
) -> dict[str, Any]:
    """Nucleus-sampling settings (top-k 20, repetition penalty 1.05)."""
    return dict(
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=TOP_K,
        max_new_tokens=max_new_tokens,
        repetition_penalty=REPETITION_PENALTY,
        eos_token_id=list(eos_ids),
        pad_token_id=tokenizer.pad_token_id,
    )


generate_texts = hf.generate_texts
