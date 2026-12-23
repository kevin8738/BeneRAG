import math

import numpy as np
import pytest

from benerag.baselines import seakr


def test_gram_logdet_of_orthogonal_states():
    torch = pytest.importorskip("torch")
    states = torch.eye(3, 8) * 5.0
    assert seakr.gram_logdet(states) == pytest.approx(3 * math.log(1 + 1e-4), abs=1e-6)  # float32 eigenvalues


def test_gram_logdet_of_identical_states_is_low():
    torch = pytest.importorskip("torch")
    states = torch.ones(3, 8)
    assert seakr.gram_logdet(states) < -15.0


def test_probe_prompt_and_middle_index():
    messages = seakr.probe_messages("Q?")
    assert messages[0]["content"] == "Answer the question. If unsure, think briefly before answering."
    assert messages[1]["content"] == "Question: Q?\nAnswer:"
    assert seakr.middle_hidden_index(32) == 16


def test_generated_lengths():
    lengths, capped = seakr.generated_lengths([[5, 6, 9], [9, 0, 0], [1, 2, 3]], [9])
    assert lengths == [3, 1, 3] and capped == [False, False, True]


def test_parse_shards():
    assert seakr.parse_shards("all", 3) == [0, 1, 2]
    assert seakr.parse_shards("0-2,5", 40) == [0, 1, 2, 5]
    with pytest.raises(ValueError):
        seakr.parse_shards("1,1", 40)


def test_merge_probe_records():
    a = [{"qid": "x", "base_uncertainty": -1.0}, {"qid": "y", "base_uncertainty": -7.0}]
    merged, dups = seakr.merge_probe_records([a, [dict(a[0])]], ["y", "x"], allow_identical_duplicates=True)
    assert [r["qid"] for r in merged] == ["y", "x"] and dups == 1
    with pytest.raises(ValueError):
        seakr.merge_probe_records([a, [{"qid": "x", "base_uncertainty": -2.0}]], ["x", "y"], True)
    with pytest.raises(ValueError):
        seakr.merge_probe_records([a], ["x", "y", "z"])


def test_gram_logdet_matches_direct_formula():
    torch = pytest.importorskip("torch")
    states = torch.tensor([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 2.0]])
    unit = states.numpy() / (np.linalg.norm(states.numpy(), axis=1, keepdims=True) + 1e-8)
    expected = np.log(np.clip(np.linalg.eigvalsh(unit @ unit.T + 1e-4 * np.eye(3)), 1e-10, None)).sum()
    assert seakr.gram_logdet(states) == pytest.approx(expected, rel=1e-5)
