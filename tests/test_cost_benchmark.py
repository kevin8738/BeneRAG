import json

import numpy as np

from benerag.baselines.rowen import parse_numbered_lines
from benerag.cost import benchmark
from benerag.cost.generator import CALLS
from benerag.generation.confidence import parse_first_token


def test_rotation_starts_at_index_mod_methods():
    methods = ["a", "b", "c"]
    assert benchmark.rotated(methods, 0) == ["a", "b", "c"]
    assert benchmark.rotated(methods, 4) == ["b", "c", "a"]


def test_generated_lengths_include_first_stop_token():
    sequences = np.array([[9, 9, 1, 2, 7, 0], [9, 9, 3, 3, 3, 3]])
    assert benchmark.generated_lengths(sequences, 2, [7, 8]) == [3, 4]


def test_token_totals():
    calls = [benchmark.call_record("a", 3, 150, 12), benchmark.call_record("b", 1, 60, 4)]
    assert benchmark.token_totals(calls) == {"input_tokens": 210, "output_tokens": 16, "c_tok": 0.25 * 210 + 16}


def test_call_settings_generate_kwargs():
    sampled = CALLS["k3_sample"].generate_kwargs(5, [1, 2])
    assert sampled == {
        "do_sample": True,
        "num_return_sequences": 3,
        "max_new_tokens": 64,
        "pad_token_id": 5,
        "eos_token_id": [1, 2],
        "repetition_penalty": 1.05,
        "use_cache": True,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20,
    }
    greedy = CALLS["confidence_greedy"].generate_kwargs(5, [1, 2])
    assert "temperature" not in greedy and greedy["max_new_tokens"] == 8
    assert CALLS["seakr_probe"].generate_kwargs(5, [1])["output_hidden_states"] is True
    assert CALLS["rowen_paraphrase"].generate_kwargs(5, [1])["temperature"] == 1.0


def test_prompt_parsers():
    assert parse_first_token(" 0.85 sure") == 0.85
    assert parse_first_token("1.7") == 0.5 and parse_first_token("high") == 0.5
    text = "Here are six questions?\n1. Who wrote it?\n2) When?\n- plain line\n(3) Where was it?"
    assert parse_numbered_lines(text, 4, "Q?") == ["Who wrote it?", "When?", "Where was it?", "Q?"]


class _FakeSystem:
    def synchronize(self):
        pass

    def finalize(self, execution):
        execution.info.pop("_router_text", None)


def _answer(system, index, question, execution):
    execution.answer, execution.retrieve, execution.score = question.upper(), index % 2 == 1, 0.5
    execution.calls.append(benchmark.call_record("x", 1, 10, 2))
    execution.clock.mark("answer_generation")


def _flaky():
    state = {"n": 0}

    def pipeline(system, index, question, execution):
        state["n"] += 1
        if state["n"] == 2:  # call 1 is the warm-up, call 2 the first measured attempt
            raise RuntimeError("first measured attempt fails")
        _answer(system, index, question, execution)

    return pipeline


def test_run_benchmark_records_retries_and_resumes(tmp_path):
    out = tmp_path / "e2e.jsonl"
    pipelines = {"a": _answer, "b": _flaky()}
    measured = [("q0", "x"), ("q1", "y")]
    meta = benchmark.RunMeta("rep1", 1, "test")
    benchmark.run_benchmark(_FakeSystem(), pipelines, ["a", "b"], measured, ["w"], out, meta)
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["qid"], r["method"], r["order_position"]) for r in records] == [
        ("q0", "a", 0),
        ("q0", "b", 1),
        ("q1", "b", 0),
        ("q1", "a", 1),
    ]
    assert all(r["error"] is None for r in records)
    assert [r["attempts"] for r in records if r["method"] == "b"] == [2, 1]
    assert records[0]["c_tok"] == 0.25 * 10 + 2 and records[0]["answer"] == "X"
    benchmark.run_benchmark(_FakeSystem(), {"a": _answer, "b": _answer}, ["a", "b"], measured, [], out, meta)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 4


def test_persistent_failure_is_recorded():
    def broken(system, index, question, execution):
        raise ValueError("no")

    execution, latency, error, attempts = benchmark.execute_with_retry(_FakeSystem(), broken, 0, "q")
    assert np.isnan(latency) and error == "ValueError('no')" and attempts == 2 and execution.answer == ""
