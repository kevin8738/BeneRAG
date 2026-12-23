"""Separate Self-RAG pass of the execution benchmark (Table 16 Self-RAG row; Appendix G.5).

Self-RAG keeps its own generator and tokenizer and runs in its own pass after the Qwen-based methods, on the same
questions, warm-up, device and timer. Its passages come from the shared BM25 corpus (top 3; the Self-RAG
implementation scores and generates from the first two). Tokens are counted by wrapping the Self-RAG model: every
forward call adds its input length, every ``generate`` call adds its prompt length and the generated tokens up to and
including the end-of-sequence token. The measured implementation repeats some forward passes, which inflates its
latency and token counts.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from benerag.cost.benchmark import ATTEMPTS, completed_pairs, token_totals
from benerag.data.shared_corpus import SharedRetriever

SELFRAG_METHOD = "selfrag"


class CountingModel:
    """Delegating wrapper that records the tokens of every forward and generate call of the wrapped model."""

    def __init__(self, model, eos_id: int):
        self.model, self.eos_id, self.calls = model, eos_id, []

    def __call__(self, input_ids, **kwargs):
        output = self.model(input_ids, **kwargs)
        self.calls.append(
            {"stage": "selfrag_forward", "n_seq": 1, "input_tokens": int(input_ids.shape[1]), "output_tokens": 0}
        )
        return output

    def generate(self, **kwargs):
        output = self.model.generate(**kwargs)
        start = kwargs["input_ids"].shape[1]
        row = output[0, start:].tolist()
        n = next((i + 1 for i, token in enumerate(row) if token == self.eos_id), len(row))
        self.calls.append({"stage": "selfrag_generate", "n_seq": 1, "input_tokens": int(start), "output_tokens": n})
        return output

    def __getattr__(self, name):
        return getattr(self.model, name)


class SharedPassages:
    """Retriever interface expected by the Self-RAG implementation, backed by the shared BM25 corpus."""

    def __init__(self, retriever: SharedRetriever, passages: np.ndarray):
        self.retriever, self.passages = retriever, passages

    def retrieve(self, query: str, top_k: int, qid: str = "") -> list[str]:
        return [str(self.passages[int(unit)]) for unit, _ in self.retriever.search(query, top_k)]


Runner = Callable[[str, str], dict]


def _timed(run: Runner, synchronize: Callable[[], None], question: str, qid: str) -> tuple[dict, float]:
    synchronize()
    started = time.perf_counter()
    result = run(question, qid)
    synchronize()
    return result, time.perf_counter() - started


def _execute(
    run: Runner, counter: CountingModel, synchronize: Callable[[], None], question: str, qid: str
) -> tuple[dict, float, str | None, int, list[dict]]:
    """Timed run retried once; returns the result, latency, last error, attempts and the recorded calls."""
    error = None
    for attempt in range(1, ATTEMPTS + 1):
        counter.calls = []
        try:
            result, latency = _timed(run, synchronize, question, qid)
            return result, latency, None, attempt, list(counter.calls)
        except Exception as exc:
            error = repr(exc)
    return {}, math.nan, error, ATTEMPTS, []


def run_selfrag_pass(
    run: Runner,
    counter: CountingModel,
    synchronize: Callable[[], None],
    measured: Sequence[tuple[str, str]],
    warmup: Sequence[tuple[str, str]],
    out_path: Path,
    pool: str,
) -> None:
    """Warm up, then time ``run(question, qid)`` on every measured question and append one record per question.

    ``run`` returns the Self-RAG result with ``answer``, ``did_retrieve`` and ``retrieve_score``.
    """
    done = {qid for qid, _ in completed_pairs(out_path)}
    for qid, question in warmup:
        _timed(run, synchronize, question, qid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as stream:
        for index, (qid, question) in enumerate(measured):
            if qid in done:
                continue
            result, latency, error, attempts, calls = _execute(run, counter, synchronize, question, qid)
            record = {
                "run_id": SELFRAG_METHOD,
                "rep": 1,
                "pool": pool,
                "qid": qid,
                "index": index,
                "method": SELFRAG_METHOD,
                "order_position": 0,
                "answer": str(result.get("answer", "")),
                "did_retrieve": bool(result.get("did_retrieve")),
                "score": result.get("retrieve_score"),
                "latency_s": latency,
                "stages_s": {},
                "calls": calls,
                **token_totals(calls),
                "info": {},
                "error": error,
                "attempts": attempts,
                "time": time.strftime("%H:%M:%S"),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
