"""API generation of the GPT-4.1 and Claude Sonnet 4.5 transfer targets (Table 4; Appendix H.1; Appendix I.1).

Same prompts as the local generators (system turn + user turn, no chat template). GPT-4.1 draws the three
no-retrieval samples in one request (``n=3``, temperature 0.8, top-p 0.95, 64 tokens); Claude Sonnet 4.5 does not
accept temperature and top-p together, so its three samples are three requests at temperature 0.8. Retrieval answers
are requested at temperature 0 with 64 tokens. GPT-4.1's confidence (``conf``) is requested at temperature 0 with 8
tokens; Claude Sonnet 4.5's confidence (``conf_requery``) is requested from the pinned snapshot at temperature 0 with
at most 1,024 output tokens (Appendix H.1), and its records keep the stop reason, model and token counts. GPT-4.1
samples 4-5 of Appendix I.1 use seed 43. API keys are read from ``OPENAI_API_KEY`` and ``ANTHROPIC_API_KEY``.

Output records: ``{"qid", "answer", "samples"}`` (llm; ``answer`` = normalized majority of the samples),
``{"qid", "samples_4_5"}`` (extra samples), ``{"qid", "raw", ...}`` (conf, conf_requery) and ``{"qid", "answer"}``
(rag).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from benerag.generation.prompts import PROMPT_TEMPLATES, job_prompt
from benerag.generation.records import bind_generation, completed_qids, require_first_samples
from benerag.text import majority_answer

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

CLAUDE_CONFIDENCE_MODEL = "claude-sonnet-4-5-20250929"
CLAUDE_CONFIDENCE_MAX_TOKENS = 1024
API_K_SAMPLES = 3


@dataclass(frozen=True)
class ApiRequest:
    """One job's request settings: sampling parameters, calls per question and, if set, the model snapshot."""

    params: dict = field(default_factory=dict)
    calls: int = 1
    model: str | None = None


@dataclass(frozen=True)
class Reply:
    """One completion and its bookkeeping fields."""

    text: str
    stop_reason: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


OPENAI_REQUESTS = {
    "llm": ApiRequest({"temperature": 0.8, "top_p": 0.95, "n": API_K_SAMPLES, "max_tokens": 64}),
    "conf": ApiRequest({"temperature": 0.0, "max_tokens": 8}),
    "rag": ApiRequest({"temperature": 0.0, "max_tokens": 64}),
    "extra": ApiRequest({"temperature": 0.8, "top_p": 0.95, "n": 2, "max_tokens": 64, "seed": 43}),
}
ANTHROPIC_REQUESTS = {
    "llm": ApiRequest({"temperature": 0.8, "max_tokens": 64}, calls=API_K_SAMPLES),
    "rag": ApiRequest({"temperature": 0.0, "max_tokens": 64}),
    "conf_requery": ApiRequest(
        {"temperature": 0.0, "max_tokens": CLAUDE_CONFIDENCE_MAX_TOKENS}, model=CLAUDE_CONFIDENCE_MODEL
    ),
}
PROMPT_JOB = {"llm": "llm", "conf": "conf", "rag": "rag", "extra": "llm", "conf_requery": "conf"}


def with_retries(call: Callable[[], object], attempts: int = 5, delay: float = 2.0, max_delay: float = 60.0):
    """Call with exponential back-off; the last failure is raised."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(min(delay * 2**attempt, max_delay))
    return None


class OpenAIGenerator:
    """Chat-completions requests (key from ``OPENAI_API_KEY``)."""

    requests = OPENAI_REQUESTS

    def __init__(self, model: str):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def replies(self, system: str, user: str, request: ApiRequest) -> list[Reply]:
        """The ``n`` choices of one request."""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response = with_retries(
            lambda: self.client.chat.completions.create(
                model=request.model or self.model, messages=messages, **request.params
            )
        )
        return [Reply((c.message.content or "").strip(), c.finish_reason, response.model) for c in response.choices]


class AnthropicGenerator:
    """Messages requests (key from ``ANTHROPIC_API_KEY``); one answer per call."""

    requests = ANTHROPIC_REQUESTS

    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def reply(self, system: str, user: str, request: ApiRequest) -> Reply:
        """Concatenated text blocks of one reply with its stop reason, model and token counts."""
        response = with_retries(
            lambda: self.client.messages.create(
                model=request.model or self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                **request.params,
            ),
            attempts=8,
        )
        text = "".join(getattr(block, "text", "") for block in (response.content or [])).strip()
        return Reply(
            text, response.stop_reason, response.model, response.usage.input_tokens, response.usage.output_tokens
        )

    def replies(self, system: str, user: str, request: ApiRequest) -> list[Reply]:
        """``request.calls`` independent replies."""
        return [self.reply(system, user, request) for _ in range(request.calls)]


BACKENDS = {"openai": OpenAIGenerator, "anthropic": AnthropicGenerator}


def _samples(replies: Sequence[Reply]) -> dict:
    samples = [r.text for r in replies]
    return {"answer": majority_answer(samples), "samples": samples}


def _requery(replies: Sequence[Reply]) -> dict:
    reply = replies[0]
    return {
        "raw": reply.text,
        "stop_reason": reply.stop_reason,
        "model": reply.model,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
    }


RECORDS: dict[str, Callable[[Sequence[Reply]], dict]] = {
    "llm": _samples,
    "extra": lambda replies: {"samples_4_5": [r.text for r in replies]},
    "conf": lambda replies: {"raw": replies[0].text},
    "conf_requery": _requery,
    "rag": lambda replies: {"answer": replies[0].text},
}


def api_record(job: str, qid: str, replies: Sequence[Reply]) -> dict:
    """Output record of one question (field layout of the local generators)."""
    return {"qid": qid, **RECORDS[job](replies)}


def run_api_job(
    generator, job: str, rows: Sequence[Mapping], extra: Mapping[str, object], out_path: Path, workers: int = 8
) -> int:
    """Request every row not yet in ``out_path`` with a thread pool; returns the number of failed rows."""
    request = generator.requests[job]
    if PROMPT_JOB[job] == "conf":
        require_first_samples((r["qid"] for r in rows), extra)
    settings = {
        "job": job,
        "model": request.model or generator.model,
        "params": request.params,
        "calls": request.calls,
        "prompt": list(PROMPT_TEMPLATES[PROMPT_JOB[job]]),
    }
    inputs = ((r["qid"], r["question"], extra.get(r["qid"])) for r in rows)
    bind_generation(out_path, settings, inputs)
    done = completed_qids(out_path, {r["qid"] for r in rows})
    todo = [r for r in rows if r["qid"] not in done]
    lock, failures = threading.Lock(), [0]

    def one(row: Mapping) -> None:
        system, user = job_prompt(PROMPT_JOB[job], row["question"], extra.get(row["qid"]))
        try:
            record = api_record(job, row["qid"], generator.replies(system, user, request))
        except Exception:
            with lock:
                failures[0] += 1
            return
        with lock, out_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return failures[0]
