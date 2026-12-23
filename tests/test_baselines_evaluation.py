import json

import numpy as np
import pandas as pd
import pytest

from benerag.baselines import rowen
from benerag.baselines.canonical import fixed_policies, gold_answers, reference_policy
from benerag.baselines.evaluation import BaselineResult, evaluate_rule, gain_columns, paired_gains, per_question_f1
from benerag.baselines.registry import decision_rule
from benerag.io import append_records, read_records, records_field


@pytest.fixture
def outcomes():
    return pd.DataFrame(
        {
            "qid": ["a", "b", "c", "d"],
            "dataset": ["squad_v1", "squad_v1", "hotpot_qa", "hotpot_qa"],
            "llm_f1": [1.0, 0.0, 0.5, 0.0],
            "rag_f1": [0.0, 1.0, 0.5, 1.0],
        }
    )


def test_policy_metrics(outcomes):
    use = np.array([False, True, True, False])
    result = BaselineResult("x", None, use, per_question_f1(use, outcomes))
    np.testing.assert_array_equal(result.served_f1, [1.0, 1.0, 0.5, 0.0])
    m = result.metrics()
    assert m["F1"] == pytest.approx(0.625) and m["RR"] == 0.5 and m["U_call"] == pytest.approx(0.575)


def test_evaluate_fixed_rule_and_gains(outcomes):
    rowen_result = evaluate_rule("rowen", decision_rule("rowen"), [1.0, 0.0, 0.5, 1.0], outcomes)
    assert rowen_result.decisions.tolist() == [False, True, True, False]
    reference = reference_policy(
        "ref", np.array([0.1, 0.9]), np.array([0.1, 0.9, 0.1, 0.9]), outcomes.iloc[[0, 1]], outcomes, tau=0.5
    )
    gains = gain_columns(reference, rowen_result, "ref - rowen")
    np.testing.assert_allclose(gains["ref - rowen F1"], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(gains["ref - rowen U"], [0.0, 0.0, 0.1, 0.9])
    ci = paired_gains(gains)
    assert ci["ref - rowen F1"]["mean"] == pytest.approx(0.25)
    assert ci["ref - rowen F1"]["ci95"][0] <= 0.25 <= ci["ref - rowen F1"]["ci95"][1]


def test_own_outcomes_override(outcomes):
    own = {"llm_f1": np.array([0.2] * 4), "rag_f1": np.array([0.2] * 4)}
    result = evaluate_rule("self_rag", decision_rule("self_rag"), [0.9, 0.1, 0.5, 0.0], outcomes, outcomes=own)
    assert result.metrics()["F1"] == pytest.approx(0.2) and result.metrics()["RR"] == 0.5


def test_fixed_policies(outcomes):
    fixed = fixed_policies(outcomes)
    assert fixed["always_rag"].metrics()["F1"] == pytest.approx(0.625)
    assert fixed["always_llm"].metrics()["RR"] == 0.0
    seakr = evaluate_rule("seakr", decision_rule("seakr"), [-7.0, -5.0, -1.0, -9.0], outcomes)
    assert seakr.tau == -6.0 and seakr.metrics()["RR"] == 0.5


def test_read_records_first_wins_and_skips_cut_lines(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text(json.dumps({"qid": 1, "z": 0.5}) + "\n" + '{"qid": "2", "z"', encoding="utf-8")
    second.write_text(
        json.dumps({"qid": "1", "z": 0.9}) + "\n" + json.dumps({"qid": "2", "z": 0.1}) + "\n", encoding="utf-8"
    )
    records = read_records([first, second])
    assert records_field(records, ["1", "2"], "z") == [0.5, 0.1]
    with pytest.raises(KeyError):
        records_field(records, ["3"], "z")


def test_append_records_closes_a_cut_line(tmp_path):
    path = tmp_path / "gen.jsonl"
    path.write_text('{"qid": "1", "z": 0.5}\n{"qid": "2", "z"', encoding="utf-8")
    append_records(path, [{"qid": "2", "z": 0.25}])
    assert records_field(read_records([path]), ["1", "2"], "z") == [0.5, 0.25]


def test_rowen_token_counts():
    torch = pytest.importorskip("torch")
    generated = torch.tensor([[5, 7, 9, 0], [5, 6, 6, 6], [8, 8, 8, 8]])
    n_out, capped = rowen.count_generated(generated, [7, 8], max_new_tokens=4)
    assert n_out == [2, 4, 1] and capped == [False, True, False]


def test_rowen_measured_overhead():
    tokens = {
        "para_in": 1,
        "para_out": 2,
        "trans_in": 3,
        "trans_out": 4,
        "en_in": [1, 1],
        "en_out": [2, 2],
        "zh_in": [1, 1],
        "zh_out": [1, 1],
        "judge_in": [5, 5],
        "judge_out": [1, 1],
    }
    assert rowen.measured_overhead([{"tokens": tokens}]) == (18.0, 14.0)


def test_rowen_batch_keeps_outputs_aligned_across_calls(monkeypatch):
    generator = object.__new__(rowen.RowenGenerator)
    monkeypatch.setattr(generator, "settings", lambda *_: {})
    monkeypatch.setattr(rowen, "MAX_SEQUENCES", 2)

    def generate(messages, kwargs, limit):
        texts = [m[0]["content"] for m in messages]
        return texts, [len(t) for t in texts], [limit] * len(texts), [len(t) == limit for t in texts]

    monkeypatch.setattr(generator, "_call", generate)
    inputs = [[{"role": "user", "content": t}] for t in ("a", "bb", "ccc")]
    assert generator.batch(inputs, do_sample=False, max_new_tokens=2) == (
        ["a", "bb", "ccc"],
        [1, 2, 3],
        [2, 2, 2],
        [False, True, False],
    )
    assert generator.batch([], do_sample=False, max_new_tokens=2) == ([], [], [], [])


def test_rowen_batches_of_a_shard():
    assert rowen.batch_indices(50, shard=1, num_shards=2) == [1, 3]
    assert rowen.batch_indices(50, shard=0, num_shards=1) == [0, 1, 2, 3, 4]


def test_self_rag_requires_each_gold_row_but_allows_empty_answers(tmp_path):
    path = tmp_path / "gold.csv"
    pd.DataFrame({"qid": ["a", "b"], "gold_answers": ["", '["Berlin"]']}).to_csv(path, index=False)
    assert gold_answers(path, ["b", "a"]) == ['["Berlin"]', ""]
    with pytest.raises(ValueError, match="missing"):
        gold_answers(path, ["b", "missing"])
