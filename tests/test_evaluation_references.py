import json

import numpy as np
import pandas as pd
import pytest

from benerag.analysis.canonical_comparison import benerag_gains, per_dataset_rows, pooled_rows
from benerag.analysis.dataset_rows import dataset_rows
from benerag.analysis.normalization import greedy_substitution, majority_of_first, scoring_aliases
from benerag.baselines.canonical import fixed_policies, reference_policy
from benerag.baselines.info_need import parse_probability
from benerag.baselines.selfrag import own_answer_f1
from benerag.io import read_records
from tests.helpers import toy_frame


def test_parse_probability():
    assert parse_probability("0.7") == pytest.approx(0.7)
    assert parse_probability("about 30%") == pytest.approx(0.3)
    assert parse_probability("7") is None
    assert parse_probability("no idea") is None


def test_own_answer_f1_matches_token_overlap():
    assert own_answer_f1("The Eiffel Tower", ["eiffel tower"]) == pytest.approx(0.8)
    assert own_answer_f1("", [""]) == 1.0
    assert own_answer_f1("x", []) == 0.0


def test_read_records_skips_truncated_lines(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(
        json.dumps({"qid": "1", "z": 1}) + "\n" + '{"qid": "2", "z"' + "\n" + json.dumps({"qid": "1", "z": 9})
    )
    assert read_records([path]) == {"1": {"qid": "1", "z": 1}}


def test_pooled_per_dataset_and_gains():
    test = toy_frame(0, 300)
    llm, rag = test["llm_f1"].to_numpy(), test["rag_f1"].to_numpy()
    items = {"Always RAG": (rag, np.ones(300)), "BeneRAG": (np.maximum(llm, rag), (rag > llm) * 1.0)}
    pooled = pooled_rows(items)
    assert pooled["Always RAG"]["u"] == pytest.approx(rag.mean() - 0.1)
    per = per_dataset_rows(items, test["dataset"].to_numpy(), n_boot=300)
    assert set(per) == {"squad_v1", "hotpot_qa", "adversarial_qa"}
    lo, hi = per["squad_v1"]["BeneRAG"]["f1_ci"]
    assert lo <= per["squad_v1"]["BeneRAG"]["f1"] <= hi
    benerag = reference_policy("benerag", np.zeros(300), rag - llm, test, test, tau=0.0)
    gains = benerag_gains(
        benerag,
        {"always_rag": fixed_policies(test)["always_rag"]},
        test["dataset"].to_numpy(),
        {"pooled": ("always_rag",), "hotpot_qa": ("always_rag",)},
    )
    assert gains["pooled"]["BeneRAG - Always RAG F1"]["mean"] >= 0
    assert set(gains) == {"pooled", "hotpot_qa"} and set(gains["hotpot_qa"]) == {"BeneRAG - Always RAG F1"}


def test_dataset_rows():
    test = toy_frame(0, 90)
    rows = dataset_rows(test, np.ones(90, bool))
    assert sum(r["n"] for r in rows.values()) == 90
    assert all(r["BeneRAG"] == pytest.approx(r["Always RAG"]) and r["RR"] == 1.0 for r in rows.values())


def test_scoring_aliases_and_majority():
    assert scoring_aliases("['a', ' ', 'b']") == ["a", "b"]
    assert scoring_aliases("[]") == [""]
    assert majority_of_first(json.dumps(["Paris.", "paris", "Lyon", "Lyon", "Lyon"])) == "Paris."


def test_greedy_substitution_fixed_decisions():
    test = pd.DataFrame({"qid": ["a", "b", "c"], "llm_f1": [0.0, 1.0, 0.0], "rag_f1": [1.0, 0.0, 1.0]})
    out = greedy_substitution(
        test, ["['x']", "['y']", "['q']"], {"a": "x", "b": "z", "c": "w"}, np.array([True, False, False])
    )
    assert out["f1_always_llm"] == pytest.approx(1 / 3, abs=1e-4) and out["f1_always_rag"] == pytest.approx(
        2 / 3, abs=1e-4
    )
    assert out["f1_benerag"] == pytest.approx(1 / 3, abs=1e-4) and out["label_change_rate"] == pytest.approx(
        1 / 3, abs=1e-4
    )
