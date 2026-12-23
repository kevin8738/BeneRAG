import json
import sys
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benerag.analysis.judge import (
    JUDGE_MODEL,
    judge_one,
    judge_requests,
    judged_sample,
    judgment_table,
    parse_ratings,
    policy_judgments,
    router_free_metrics,
)
from experiments.evaluation import semantic_judge as cli


def branches(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "qid": [f"q{i:03d}" for i in range(n)],
            "dataset": rng.choice(["squad_v1", "hotpot_qa", "adversarial_qa"], n, p=[0.5, 0.4, 0.1]),
            "question": ["What?"] * n,
            "gold_answers": ["['a', '']"] * n,
            "llm_answers": [json.dumps(["a", "b", "a"])] * n,
            "rag_answer": [""] * n,
        }
    )


def test_parse_ratings():
    assert parse_ratings('Sure: {"A": 2, "B": 0}') == (2, 0)
    assert parse_ratings('{"A": 3, "B": 0}') == (None, None)
    assert parse_ratings("no json") == (None, None)


def test_sample_is_proportional_and_deterministic():
    b = branches()
    s1, s2 = judged_sample(b, n=50), judged_sample(b, n=50)
    assert len(s1) == 50 and s1["qid"].is_monotonic_increasing
    pd.testing.assert_frame_equal(s1, s2)
    counts = s1["dataset"].value_counts()
    expected = b["dataset"].value_counts() * 50 / len(b)
    assert all(abs(counts[d] - expected[d]) < 1 for d in counts.index)


def test_requests_put_answers_in_flagged_order():
    req = judge_requests(judged_sample(branches(), n=10))
    for r in req:
        a_line = r["user"].split("Answer A: ")[1].split("\n")[0]
        assert a_line == ("a" if r["llm_is_A"] else "(empty)")
        assert "Reference answers (any one suffices): a\n" in r["user"]


class FakeClient:
    def __init__(self, text):
        self.responses = SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                output_text=text, model=kw["model"], id="r1", usage=SimpleNamespace(input_tokens=5, output_tokens=2)
            )
        )


def test_judge_one_maps_ratings_back():
    rec = judge_one(FakeClient('{"A": 2, "B": 1}'), {"qid": "q", "llm_is_A": False, "system": "", "user": ""})
    assert rec is not None
    assert (rec["llm_rating"], rec["rag_rating"]) == (1, 2) and rec["model_snapshot"] == JUDGE_MODEL
    assert (
        judge_one(FakeClient("bad"), {"qid": "q", "llm_is_A": True, "system": "", "user": ""}, sleep=lambda s: None)
        is None
    )


def test_scoring():
    judged = judgment_table(
        [
            {"qid": "b", "llm_rating": 0, "rag_rating": 2},
            {"qid": "a", "llm_rating": 2, "rag_rating": 1},
            {"qid": "b", "llm_rating": 1, "rag_rating": 2},
        ],
        ["a", "b"],
    )
    free = router_free_metrics(judged, np.array([0, 1]))
    assert free["benefit_label_agreement"] == 1.0 and free["Always LLM lenient"] == 1.0
    pol = policy_judgments(judged, np.array([False, True]))
    assert pol["semantic all BeneRAG"] == 1.0 and pol["semantic skipped Always RAG"] == 0.0
    assert pol["n_skip"] == 1 and pol["n_invoke"] == 1


def test_semantic_judge_rejects_stale_inputs_before_paid_calls_or_scoring(tmp_path, monkeypatch):
    args = Namespace(
        requests=tmp_path / "requests.jsonl", judgments=tmp_path / "judgments.jsonl", confirm_api=True, workers=1
    )
    drawn = judged_sample(branches(), n=2)
    monkeypatch.setattr(cli, "sample", lambda _: drawn)
    calls = []

    def client(**kwargs):
        calls.append(True)
        return FakeClient('{"A": 2, "B": 1}')

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    cli.prepare(args)
    cli.judge(args)
    cli.judge(args)
    assert len(calls) == 1 and len(args.judgments.read_text().splitlines()) == 2
    original = {p: p.read_bytes() for p in tmp_path.iterdir()}
    drawn.loc[0, "rag_answer"] = "replacement"
    for action in [cli.prepare, cli.judge, cli.score]:
        with pytest.raises(ValueError):
            action(args)
    assert original == {p: p.read_bytes() for p in tmp_path.iterdir()}
    drawn.loc[0, "rag_answer"] = ""
    args.requests.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cli.judge(args)
    args.requests.write_bytes(original[args.requests])
    args.judgments.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cli.score(args)
    args.judgments.write_bytes(original[args.judgments])
    monkeypatch.setitem(cli.JUDGE_PARAMS, "temperature", 1.0)
    for action in [cli.judge, cli.score]:
        with pytest.raises(ValueError):
            action(args)
    assert len(calls) == 1


def test_missing_judgments_signal_failure_and_retry_only_pending(tmp_path, monkeypatch):
    args = Namespace(
        requests=tmp_path / "requests.jsonl", judgments=tmp_path / "judgments.jsonl", confirm_api=True, workers=1
    )
    drawn = judged_sample(branches(), n=2)
    monkeypatch.setattr(cli, "sample", lambda _: drawn)
    calls = []
    client = FakeClient('{"A": 2, "B": 1}')
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")

    def flaky_judge(client, request):
        calls.append(request["qid"])
        return None if len(calls) == 1 else judge_one(client, request)

    monkeypatch.setattr(cli, "judge_one", flaky_judge)
    cli.prepare(args)
    with pytest.raises(SystemExit, match="1 judgment"):
        cli.judge(args)
    cli.judge(args)
    assert calls == [*drawn.qid, drawn.qid.iloc[0]]
    records = cli.read_jsonl(args.judgments)
    records[0]["rag_rating"] = 5
    cli.write_jsonl(args.judgments, records)
    with pytest.raises(ValueError, match="rating"):
        cli.judge(args)
    assert len(calls) == 3
