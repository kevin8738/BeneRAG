"""Decoding settings and the generator registry (Appendix A.1; Appendix H.1; Appendix H.9).

Every local generator decodes in float16 with the same rules: ``llm`` draws K samples (temperature 0.8, top-p 0.95,
top-k 20, repetition penalty 1.05, 64 new tokens), ``conf`` and ``rag`` are greedy (8 and 64 new tokens, repetition
penalty 1.05). Generation stops at the model's end-of-turn tokens; padding is on the left. Every open-weight model is
pinned to a Hub commit; Qwen3.5-9B renders its chat template with ``enable_thinking=False``.

Branch generators run the three jobs of Appendix A.1 over the source inputs of the canonical split: five samples per
question (the first K = 3 are used), first-token confidence values and chunk seeding. They are Qwen3.5-9B, the source
generator, and Qwen2.5-7B-Instruct, which is a generator-transfer target (Table 4, Appendix H.1) and the source
generator of the Appendix H.9 comparison (Table H.6). Qwen2.5-7B-Instruct's ``generation_config.json`` sets top-k 20
and repetition penalty 1.05; both are passed explicitly. The open-weight targets of Appendix H.1 (Llama, Phi, EXAONE)
draw K = 3 samples with process seeding.

Seeding rules:
``chunk``   rows are processed in fixed 2,500-row chunks; ``torch.manual_seed(42 + chunk)`` before each chunk
            (branch generators and the transfer suite).
``process`` ``torch.manual_seed(seed)`` once per process or shard before its first batch (open-weight targets).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SEED_BASE = 42
CHUNK_ROWS = 2500
TARGET_SEED = 42
EXTRA_SAMPLES_SEED = 43
REPETITION_PENALTY = 1.05
SAMPLED_MAX_NEW_TOKENS = 64
TEMPERATURE = 0.8
TOP_P = 0.95
TOP_K = 20
# End-of-turn tokens of the Qwen chat templates; Qwen3.5-9B maps them to these ids and pads with <|endoftext|>.
QWEN3_EOS = ("<|im_end|>", "<|endoftext|>")
QWEN35_EOS_IDS = (248046, 248044)
QWEN35_PAD_TOKEN = "<|endoftext|>"
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
# Default batch sizes of the branch jobs (fp16 outputs can depend on the batch composition; each run records its own).
BRANCH_BATCH_SIZES = {"llm": 48, "conf": 256, "rag": 128}


@dataclass(frozen=True)
class Decoding:
    """Hugging Face ``generate`` arguments of one job (end-of-turn and padding ids are added at load time)."""

    do_sample: bool
    max_new_tokens: int
    repetition_penalty: float = REPETITION_PENALTY
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    num_return_sequences: int | None = None

    def generate_kwargs(self) -> dict[str, object]:
        """Keyword arguments for ``model.generate`` (unset sampling fields are omitted)."""
        names = (
            "do_sample",
            "temperature",
            "top_p",
            "top_k",
            "num_return_sequences",
            "max_new_tokens",
            "repetition_penalty",
        )
        return {n: getattr(self, n) for n in names if getattr(self, n) is not None}


def sampled(k: int) -> Decoding:
    """No-retrieval sampling of ``k`` answers."""
    return Decoding(
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        num_return_sequences=k,
        max_new_tokens=SAMPLED_MAX_NEW_TOKENS,
    )


CONFIDENCE_DECODING = Decoding(do_sample=False, max_new_tokens=8)
RAG_DECODING = Decoding(do_sample=False, max_new_tokens=64)


def job_decoding(job: str, k: int) -> Decoding:
    """Decoding of a job for a generator that draws ``k`` no-retrieval samples."""
    return {"llm": sampled(k), "conf": CONFIDENCE_DECODING, "rag": RAG_DECODING}[job]


@dataclass(frozen=True)
class GeneratorSpec:
    """A generator: model id and revision, backend, number of no-retrieval samples, chat and seeding rules."""

    model: str
    backend: str = "hf"
    revision: str | None = None
    k_samples: int = 3
    seeding: str = "process"
    chat_template_kwargs: dict = field(default_factory=dict)
    eos_tokens: tuple[str, ...] | None = None
    trust_remote_code: bool = False

    def decoding(self, job: str, k: int | None = None) -> Decoding:
        """Decoding of ``job`` (``k`` overrides the number of samples, e.g. for extra samples)."""
        return job_decoding(job, self.k_samples if k is None else k)


GENERATORS: dict[str, GeneratorSpec] = {
    "qwen35_9b": GeneratorSpec(
        "Qwen/Qwen3.5-9B",
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        k_samples=5,
        seeding="chunk",
        chat_template_kwargs={"enable_thinking": False},
        eos_tokens=QWEN3_EOS,
    ),
    "qwen25_7b": GeneratorSpec(
        "Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        k_samples=5,
        seeding="chunk",
        eos_tokens=QWEN3_EOS,
    ),
    "llama": GeneratorSpec("meta-llama/Llama-3.1-8B-Instruct", revision="0e9e39f249a16976918f6564b8830bc894c89659"),
    "phi": GeneratorSpec("microsoft/Phi-3.5-mini-instruct", revision="2fe192450127e6a83f7441aef6e3ca586c338b77"),
    "exaone": GeneratorSpec(
        "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct",
        revision="ccce25bd39c141fe053e0bc75818a8f5fe962802",
        trust_remote_code=True,
    ),
    "gpt41": GeneratorSpec("gpt-4.1", backend="openai"),
    "claude": GeneratorSpec("claude-sonnet-4-5", backend="anthropic"),
}
SOURCE_GENERATOR = "qwen35_9b"
QWEN25_GENERATOR = "qwen25_7b"
BRANCH_GENERATORS = (SOURCE_GENERATOR, QWEN25_GENERATOR)


def source_settings_check(key: str = SOURCE_GENERATOR) -> dict[str, dict[str, object]]:
    """Decoding fields every branch shard of a branch generator must have recorded, per job."""
    return {job: job_decoding(job, GENERATORS[key].k_samples).generate_kwargs() for job in ("llm", "conf", "rag")}
