"""Execution-benchmark harness of Table 16 (Appendix G.5): timing, token records, method rotation and warm-up.

Each (question, method) execution is timed from the question string to the returned answer string with
``torch.cuda.synchronize`` immediately before the timer starts and stops; scoring is outside the timed span. A separate
warm-up set runs through every method first. Per question, the method list is rotated to start at position
(question index mod number of methods). Failed executions are retried once; a persistent failure is recorded with an
empty answer and NaN latency. Records are appended to ``e2e.jsonl`` and running the command again skips the
(qid, method) pairs already recorded; every sampled call is seeded from the question index, so resumption reproduces
the same draws.

Token accounting per generation call: input = prompt tokens x returned sequences, output = generated tokens up to and
including the end-of-sequence token, summed over sequences; C_tok = sum over calls of 0.25 x input + output.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from benerag.cost.accounting import INPUT_WEIGHT
from benerag.io import read_jsonl

METHODS = ("always_llm", "always_rag", "qb", "benerag_par", "benerag_seq", "adaptive_rag", "skr", "seakr", "rowen")
SLOW_METHODS = ("seakr", "rowen")
FAST_METHODS = tuple(m for m in METHODS if m not in SLOW_METHODS)
METHOD_SETS = {"all": METHODS, "fast": FAST_METHODS}

NO_RETRIEVAL_SEED = 1000
SEAKR_SEED = 2000
ROWEN_SEED = 3000
WARMUP_INDEX = 900000
ATTEMPTS = 2


def rotated(methods: Sequence[str], index: int) -> list[str]:
    """Method order for the question at ``index``: the list rotated to start at index mod len(methods)."""
    k = index % len(methods)
    return list(methods[k:]) + list(methods[:k])


class Clock:
    """Accumulates wall-clock time per named stage since the last mark."""

    def __init__(self):
        self.stages: dict[str, float] = {}
        self.last = time.perf_counter()

    def mark(self, stage: str) -> None:
        tick = time.perf_counter()
        self.stages[stage] = self.stages.get(stage, 0.0) + (tick - self.last)
        self.last = tick


@dataclass
class Execution:
    """What one method returned for one question, with its calls, stage times and diagnostics."""

    answer: str = ""
    retrieve: bool = False
    score: float | None = None
    calls: list[dict] = field(default_factory=list)
    clock: Clock = field(default_factory=Clock)
    info: dict = field(default_factory=dict)


def generated_lengths(sequences, prompt_length: int, eos_ids: Iterable[int]) -> list[int]:
    """Generated tokens per returned sequence, up to and including the first end-of-sequence token."""
    eos = set(eos_ids)
    lengths = []
    for row in sequences[:, prompt_length:].tolist():
        lengths.append(next((i + 1 for i, token in enumerate(row) if token in eos), len(row)))
    return lengths


def call_record(stage: str, count: int, input_tokens: int, output_tokens: int) -> dict:
    """Token record of one generation call."""
    return {"stage": stage, "n_seq": count, "input_tokens": input_tokens, "output_tokens": output_tokens}


def token_totals(calls: Sequence[dict], input_weight: float = INPUT_WEIGHT) -> dict[str, float]:
    """Summed input and output tokens and the C_tok of a list of call records."""
    return {
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "c_tok": sum(input_weight * c["input_tokens"] + c["output_tokens"] for c in calls),
    }


class BenchmarkSystem(Protocol):
    """Hooks needed by the harness around a timed pipeline."""

    def synchronize(self) -> None: ...
    def finalize(self, execution: Execution) -> None: ...


System = TypeVar("System", bound=BenchmarkSystem)
Pipeline = Callable[[System, int, str, Execution], None]


def timed_execution(system: System, pipeline: Pipeline[System], index: int, question: str) -> tuple[Execution, float]:
    """Run one method pipeline under the synchronized wall-clock timer."""
    system.synchronize()
    started = time.perf_counter()
    execution = Execution()
    pipeline(system, index, question, execution)
    system.synchronize()
    return execution, time.perf_counter() - started


def execute_with_retry(
    system: System, pipeline: Pipeline[System], index: int, question: str
) -> tuple[Execution, float, str | None, int]:
    """Timed execution retried once; returns the execution, latency, last error and attempts."""
    error = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            execution, latency = timed_execution(system, pipeline, index, question)
            return execution, latency, None, attempt
        except Exception as exc:
            error = repr(exc)
    return Execution(), math.nan, error, ATTEMPTS


@dataclass(frozen=True)
class RunMeta:
    """Identifiers written into every record of a run."""

    run_id: str
    rep: int
    pool: str


def make_record(
    meta: RunMeta,
    qid: str,
    index: int,
    method: str,
    position: int,
    execution: Execution,
    latency: float,
    error: str | None,
    attempts: int,
) -> dict:
    """One ``e2e.jsonl`` record."""
    return {
        "run_id": meta.run_id,
        "rep": meta.rep,
        "pool": meta.pool,
        "qid": qid,
        "index": index,
        "method": method,
        "order_position": position,
        "answer": execution.answer,
        "did_retrieve": bool(execution.retrieve),
        "score": execution.score,
        "latency_s": latency,
        "stages_s": execution.clock.stages,
        "calls": execution.calls,
        **token_totals(execution.calls),
        "info": execution.info,
        "error": error,
        "attempts": attempts,
        "time": time.strftime("%H:%M:%S"),
    }


def completed_pairs(path: Path) -> set[tuple[str, str]]:
    """(qid, method) pairs already recorded in an ``e2e.jsonl`` file."""
    return {(r["qid"], r["method"]) for r in read_jsonl(path)} if path.exists() else set()


def warm_up(
    system: System, pipelines: Mapping[str, Pipeline[System]], methods: Sequence[str], questions: Sequence[str]
) -> None:
    """Run every method on the warm-up questions (results discarded)."""
    for w, question in enumerate(questions):
        for method in methods:
            timed_execution(system, pipelines[method], WARMUP_INDEX + w, question)


def run_benchmark(
    system: System,
    pipelines: Mapping[str, Pipeline[System]],
    methods: Sequence[str],
    measured: Sequence[tuple[str, str]],
    warmup: Sequence[str],
    out_path: Path,
    meta: RunMeta,
    progress_every: int = 25,
) -> None:
    """Warm up, then execute every method on every measured (qid, question) in rotated order, appending records."""
    done = completed_pairs(out_path)
    warm_up(system, pipelines, methods, warmup)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as stream:
        for index, (qid, question) in enumerate(measured):
            for position, method in enumerate(rotated(methods, index)):
                if (qid, method) in done:
                    continue
                execution, latency, error, attempts = execute_with_retry(system, pipelines[method], index, question)
                system.finalize(execution)
                record = make_record(meta, qid, index, method, position, execution, latency, error, attempts)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
            if (index + 1) % progress_every == 0 or index + 1 == len(measured):
                print(f"[{meta.run_id}] {index + 1}/{len(measured)}", flush=True)
