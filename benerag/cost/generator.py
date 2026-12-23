"""Generation calls of the cost measurements (Appendix G.5; Tables 15 and 16): chat rendering and decoding.

The generator identity and decoding values are those of ``benerag.generation.settings``. Qwen3.5-9B ships no generation
config, so every call passes top-k 20 on sampled calls, repetition penalty 1.05, end-of-sequence tokens
``<|im_end|>`` and ``<|endoftext|>`` and padding ``<|endoftext|>`` explicitly. Chat templates are rendered with thinking
disabled; the template then ends every prompt with an empty thinking block, which the generator sees and the token
accounting counts (the four input tokens of the empty thinking block, Appendix G.5).
"""

from __future__ import annotations

from dataclasses import dataclass

from benerag.baselines import rowen, seakr
from benerag.data.shared_corpus import BUDGET_TOKENIZER, BUDGET_TOKENIZER_REVISION
from benerag.generation.prompts import Messages, render_messages
from benerag.generation.settings import (
    GENERATORS,
    QWEN3_EOS,
    QWEN35_PAD_TOKEN,
    REPETITION_PENALTY,
    SAMPLED_MAX_NEW_TOKENS,
    SOURCE_GENERATOR,
    TEMPERATURE,
    TOP_K,
    TOP_P,
)

SOURCE = GENERATORS[SOURCE_GENERATOR]
GENERATOR_NAME = SOURCE.model
GENERATOR_REVISION = SOURCE.revision
TEMPLATE_KWARGS = SOURCE.chat_template_kwargs
EOS_TOKENS = QWEN3_EOS
PAD_TOKEN = QWEN35_PAD_TOKEN
THINK_BLOCK = "<think>\n\n</think>\n\n"
# Appendices G.5 and H.3: the 768-token shared-corpus context budget is packed with the Qwen2.5 tokenizer, so the
# context strings equal those of the shared-corpus branch generation.
PACK_TOKENIZER_NAME = BUDGET_TOKENIZER
PACK_TOKENIZER_REVISION = BUDGET_TOKENIZER_REVISION


def chat_prompt(tokenizer, messages: Messages) -> str:
    """Chat-templated prompt string with the generation prompt appended and thinking disabled."""
    return render_messages(tokenizer, messages, TEMPLATE_KWARGS)


def think_block_tokens(tokenizer) -> int:
    """Number of tokens of the empty thinking block that ends every chat-templated prompt (four in Appendix G.5)."""
    probe = chat_prompt(tokenizer, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    if not probe.endswith(THINK_BLOCK):
        raise ValueError("chat template does not end with the empty thinking block")
    return len(tokenizer(THINK_BLOCK, add_special_tokens=False)["input_ids"])


@dataclass(frozen=True)
class CallSettings:
    """Decoding settings of one kind of generation call."""

    sample: bool
    max_new_tokens: int
    count: int = 1
    temperature: float = TEMPERATURE
    hidden_states: bool = False

    def generate_kwargs(self, pad_id: int, eos_ids: list[int]) -> dict:
        """Keyword arguments of ``model.generate`` for this call."""
        kwargs = {
            "do_sample": self.sample,
            "num_return_sequences": self.count,
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": list(eos_ids),
            "repetition_penalty": REPETITION_PENALTY,
            "use_cache": True,
        }
        if self.sample:
            kwargs.update(temperature=self.temperature, top_p=TOP_P, top_k=TOP_K)
        if self.hidden_states:
            kwargs.update(output_hidden_states=True, return_dict_in_generate=True)
        return kwargs


ANSWER_MAX_NEW = SAMPLED_MAX_NEW_TOKENS
CONFIDENCE_MAX_NEW = 8

CALLS: dict[str, CallSettings] = {
    "k3_sample": CallSettings(sample=True, max_new_tokens=ANSWER_MAX_NEW, count=3),
    "k1_sample_seq": CallSettings(sample=True, max_new_tokens=ANSWER_MAX_NEW),
    "rag_greedy": CallSettings(sample=False, max_new_tokens=ANSWER_MAX_NEW),
    "confidence_greedy": CallSettings(sample=False, max_new_tokens=CONFIDENCE_MAX_NEW),
    "seakr_probe": CallSettings(sample=True, max_new_tokens=ANSWER_MAX_NEW, count=seakr.K_SAMPLES, hidden_states=True),
    "rowen_paraphrase": CallSettings(
        sample=True, max_new_tokens=rowen.MAX_NEW_TOKENS["paraphrase"], temperature=rowen.PARAPHRASE_TEMPERATURE
    ),
    "rowen_translate": CallSettings(sample=False, max_new_tokens=rowen.MAX_NEW_TOKENS["translate"]),
    "rowen_answer": CallSettings(sample=False, max_new_tokens=rowen.MAX_NEW_TOKENS["answer"]),
    "rowen_judge": CallSettings(sample=False, max_new_tokens=rowen.MAX_NEW_TOKENS["judge"]),
}
