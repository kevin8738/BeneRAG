"""Per-method pipelines of the execution benchmark (Table 16; Appendix G.5), from question string to answer string.

All Qwen-based methods share the generator, the answer branches and the retrieval branch:
  no retrieval   K=3 samples (T 0.8, top-p 0.95, top-k 20, 64 new tokens) in one call with three returned
                 sequences, seeded with 1000 + question index; the normalized majority answer is returned
  retrieval      BM25 top-3 shared-corpus passages packed to 768 tokens with the Qwen2.5 tokenizer (Appendix G.5),
                 greedy answer (64 new tokens)
Method-specific steps:
  always_llm / always_rag   one branch
  qb, adaptive_rag, skr     question-only router, then one branch
  benerag_par / _seq        K=3 observation samples (one call / three seeded-once calls), greedy confidence call
                            (8 new tokens) on sample 1, router on the observation text; skipping returns the
                            observation's own majority answer
  seakr                     k=3 sampled probe continuations with hidden states (seed 2000 + index); retrieve when the
                            Gram log-determinant of the middle-layer last-step states exceeds delta
  rowen                     Rowen-CL consistency check: K=6 paraphrases (T 1.0, seed 3000 + index), Chinese
                            translation, 6 English and 6 Chinese greedy answers, 6 equivalence judgements;
                            retrieve when the share of equivalent pairs is below 0.6
Router encoder tokens are recorded after the timed span (``ExecutionSystem.finalize``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benerag.baselines import rowen as rowen_cl
from benerag.baselines.seakr import UNCERTAINTY_DELTA, gram_logdet, probe_messages
from benerag.cost.benchmark import (
    NO_RETRIEVAL_SEED,
    ROWEN_SEED,
    SEAKR_SEED,
    Execution,
    Pipeline,
    call_record,
    generated_lengths,
)
from benerag.cost.generator import CALLS, EOS_TOKENS, chat_prompt
from benerag.cost.question_routers import AdaptiveRagRouter, SkrRouter, TextRouter
from benerag.data.shared_corpus import BUDGET_TOP_K, SharedRetriever, budget_context
from benerag.generation.confidence import parse_first_token
from benerag.generation.prompts import Messages, job_messages
from benerag.router.serialize import serialize_observation
from benerag.text import majority_answer


@dataclass
class RetrievalBranch:
    """Shared-corpus retrieval: BM25 index, passage texts, packing tokenizer and context budget."""

    retriever: SharedRetriever
    passages: np.ndarray
    pack_tokenizer: object
    budget: int


@dataclass
class Routers:
    """Decision components of the routed methods (only those of the executed methods need to be set)."""

    benerag: TextRouter | None = None
    qb: TextRouter | None = None
    adaptive_rag: AdaptiveRagRouter | None = None
    skr: SkrRouter | None = None
    seakr_layer: int | None = None
    seakr_delta: float = UNCERTAINTY_DELTA


class ExecutionSystem:
    """Generator, retrieval branch and routers, with the generation call that records tokens."""

    def __init__(self, model, tokenizer, device: str, retrieval: RetrievalBranch, routers: Routers):
        import torch

        self.torch, self.model, self.tokenizer, self.device = torch, model, tokenizer, device
        self.retrieval, self.routers = retrieval, routers
        self.eos_ids = [tokenizer.convert_tokens_to_ids(token) for token in EOS_TOKENS]
        self.pad_id = tokenizer.pad_token_id
        self.n_layers = model.config.get_text_config().num_hidden_layers
        if routers.seakr_layer is None:
            routers.seakr_layer = self.n_layers // 2

    def synchronize(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def seed(self, value: int) -> None:
        self.torch.manual_seed(value)

    def call(self, stage: str, calls: list[dict], messages: Messages, kind: str) -> tuple[list[str], float | None]:
        """One generation call; returns the stripped texts and, for hidden-state calls, the SeaKR uncertainty."""
        settings = CALLS[kind]
        encoded = self.tokenizer([chat_prompt(self.tokenizer, messages)], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            output = self.model.generate(**encoded, **settings.generate_kwargs(self.pad_id, self.eos_ids))
        sequences = output.sequences if settings.hidden_states else output
        start = encoded["input_ids"].shape[1]
        texts = [text.strip() for text in self.tokenizer.batch_decode(sequences[:, start:], skip_special_tokens=True)]
        calls.append(
            call_record(
                stage,
                settings.count,
                int(encoded["attention_mask"].sum().item()) * settings.count,
                int(sum(generated_lengths(sequences, start, self.eos_ids))),
            )
        )
        if not settings.hidden_states:
            return texts, None
        if len(output.hidden_states[-1]) != self.n_layers + 1:
            raise RuntimeError("hidden states per generation step do not equal layers + 1")
        last = output.hidden_states[-1][self.routers.seakr_layer]
        states = self.torch.stack([last[i, 0, :].float().cpu() for i in range(settings.count)])
        return texts, gram_logdet(states)

    def parallel_samples(
        self, index: int, question: str, calls: list[dict], stage: str = "no_retrieval_answer"
    ) -> tuple[list[str], str]:
        """K=3 samples in one call and their majority answer."""
        self.seed(NO_RETRIEVAL_SEED + index)
        samples, _ = self.call(stage, calls, job_messages("llm", question), "k3_sample")
        return samples, majority_answer(samples)

    def sequential_samples(self, index: int, question: str, calls: list[dict]) -> tuple[list[str], str]:
        """K=3 samples from three single-sample calls (seeded once) and their majority answer."""
        self.seed(NO_RETRIEVAL_SEED + index)
        samples = [
            self.call(f"observation_sample_{j + 1}", calls, job_messages("llm", question), "k1_sample_seq")[0][0]
            for j in range(3)
        ]
        return samples, majority_answer(samples)

    def retrieval_answer(self, question: str, execution: Execution) -> str:
        """Retrieve, pack the context and generate the greedy retrieval answer."""
        branch = self.retrieval
        ids = [int(unit) for unit, _ in branch.retriever.search(question, BUDGET_TOP_K)]
        context, context_tokens = budget_context(branch.passages[ids].tolist(), branch.pack_tokenizer, branch.budget)
        execution.clock.mark("retrieval")
        texts, _ = self.call("rag_answer", execution.calls, job_messages("rag", question, context), "rag_greedy")
        execution.clock.mark("answer_generation")
        execution.info.update(passage_ids=ids, context_tokens=int(context_tokens))
        return texts[0]

    def confidence(self, question: str, sample: str, calls: list[dict]) -> tuple[float, str]:
        texts, _ = self.call("confidence", calls, job_messages("conf", question, sample), "confidence_greedy")
        return parse_first_token(texts[0]), texts[0]

    def answer_after_routing(self, index: int, question: str, execution: Execution) -> None:
        """Retrieval answer when the decision says so, otherwise the K=3 no-retrieval answer."""
        if execution.retrieve:
            execution.answer = self.retrieval_answer(question, execution)
            return
        _, execution.answer = self.parallel_samples(index, question, execution.calls)
        execution.clock.mark("answer_generation")

    def finalize(self, execution: Execution) -> None:
        """Record router encoder tokens (outside the timed span)."""
        pending = execution.info.pop("_router_text", None)
        if pending is not None:
            name, text = pending
            execution.info["router_input_tokens"] = getattr(self.routers, name).input_tokens(text)


def always_llm(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    _, execution.answer = system.parallel_samples(index, question, execution.calls)
    execution.clock.mark("answer_generation")


def always_rag(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    execution.retrieve = True
    execution.answer = system.retrieval_answer(question, execution)


def _route_then_answer(
    system: ExecutionSystem, index: int, question: str, execution: Execution, score: float, tau: float
) -> None:
    execution.score, execution.retrieve = score, score > tau
    execution.clock.mark("routing")
    system.answer_after_routing(index, question, execution)


def qb(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    router = system.routers.qb
    if router is None:
        raise RuntimeError("Q-B router not loaded")
    text = f"Question: {question}"
    execution.info["_router_text"] = ("qb", text)
    _route_then_answer(system, index, question, execution, router.score(text), router.tau)


def adaptive_rag(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    router = system.routers.adaptive_rag
    if router is None:
        raise RuntimeError("Adaptive-RAG router not loaded")
    score, n_tokens = router.score(question)
    execution.info.update(router_input_tokens=n_tokens, router_decoder_steps=1)
    _route_then_answer(system, index, question, execution, score, router.tau)


def skr(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    router = system.routers.skr
    if router is None:
        raise RuntimeError("SKR router not loaded")
    score, n_tokens = router.score(question)
    execution.info["router_input_tokens"] = n_tokens
    _route_then_answer(system, index, question, execution, score, router.tau)


def _benerag(
    system: ExecutionSystem,
    index: int,
    question: str,
    execution: Execution,
    sampler: Callable[[int, str, list[dict]], tuple[list[str], str]],
) -> None:
    router = system.routers.benerag
    if router is None:
        raise RuntimeError("BeneRAG router not loaded")
    samples, majority = sampler(index, question, execution.calls)
    confidence, raw = system.confidence(question, samples[0], execution.calls)
    execution.clock.mark("observation")
    text = serialize_observation(question, samples, confidence)
    execution.score = router.score(text)
    execution.info.update(
        _router_text=("benerag", text),
        confidence_raw=raw,
        confidence=confidence,
        samples=samples,
        majority=majority,
        router_text=text,
    )
    execution.retrieve = execution.score > router.tau
    execution.clock.mark("routing")
    execution.answer = system.retrieval_answer(question, execution) if execution.retrieve else majority


def benerag_parallel(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    _benerag(
        system,
        index,
        question,
        execution,
        lambda i, q, calls: system.parallel_samples(i, q, calls, stage="observation_samples"),
    )


def benerag_sequential(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    _benerag(system, index, question, execution, system.sequential_samples)


def seakr(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    system.seed(SEAKR_SEED + index)
    _, uncertainty = system.call("seakr_probe", execution.calls, probe_messages(question), "seakr_probe")
    if uncertainty is None:
        raise RuntimeError("SeaKR probe did not return uncertainty")
    execution.clock.mark("observation")
    _route_then_answer(system, index, question, execution, uncertainty, system.routers.seakr_delta)


def _rowen_consistency(system: ExecutionSystem, index: int, question: str, calls: list[dict]) -> float:
    """Share of paraphrase pairs whose English and Chinese answers are judged equivalent."""
    system.seed(ROWEN_SEED + index)
    raw, _ = system.call("rowen_paraphrase", calls, rowen_cl.paraphrase_messages(question), "rowen_paraphrase")
    paraphrases = rowen_cl.parse_numbered_lines(raw[0], rowen_cl.K, question)
    raw, _ = system.call("rowen_translate", calls, rowen_cl.translate_messages(paraphrases), "rowen_translate")
    translated = rowen_cl.parse_numbered_lines(raw[0], rowen_cl.K, question)
    english = [
        system.call(f"rowen_answer_en_{i + 1}", calls, rowen_cl.english_answer_messages(p), "rowen_answer")[0][0]
        for i, p in enumerate(paraphrases)
    ]
    chinese = [
        system.call(f"rowen_answer_zh_{i + 1}", calls, rowen_cl.chinese_answer_messages(p), "rowen_answer")[0][0]
        for i, p in enumerate(translated)
    ]
    judgements = [
        system.call(f"rowen_judge_{i + 1}", calls, rowen_cl.judge_messages(question, a1, a2), "rowen_judge")[0][0]
        for i, (a1, a2) in enumerate(zip(english, chinese, strict=True))
    ]
    return float(np.mean(rowen_cl.verdict_values(judgements)))


def rowen(system: ExecutionSystem, index: int, question: str, execution: Execution) -> None:
    consistency = _rowen_consistency(system, index, question, execution.calls)
    execution.clock.mark("observation")
    execution.score, execution.retrieve = consistency, consistency < rowen_cl.CONSISTENCY_THRESHOLD
    execution.clock.mark("routing")
    system.answer_after_routing(index, question, execution)


PIPELINES: dict[str, Pipeline[ExecutionSystem]] = {
    "always_llm": always_llm,
    "always_rag": always_rag,
    "qb": qb,
    "benerag_par": benerag_parallel,
    "benerag_seq": benerag_sequential,
    "adaptive_rag": adaptive_rag,
    "skr": skr,
    "seakr": seakr,
    "rowen": rowen,
}
