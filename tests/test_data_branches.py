import json

import pandas as pd
import pytest

from benerag.data.branches import MERGED_OUTPUT_COLUMNS, load_job, merge_branch_outputs
from benerag.router.frame import build_router_frame

QIDS = ["q1", "q2", "q3"]


def questions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "qid": QIDS,
            "dataset": ["squad_v1"] * 3,
            "question": ["Who?", "When?", "Where?"],
            "gold_answers": ["['Ann']", "['1999']", "['Rome', 'Roma']"],
            "source_document": ["d1", "d2", "d3"],
        }
    )


RAW = {
    "llm": {
        "q1": {"samples": ["Ann", "Bob", "ann", "x", "y"], "answer": "x"},
        "q2": {"samples": ["1998", "1999", "1998", "1999", "1999"]},
        "q3": {"samples": ["Paris", "Paris", "Rome", "Rome", "Rome"]},
    },
    "conf": {q: {"self_confidence_score": v} for q, v in zip(QIDS, [0.9, 0.5, 0.2], strict=True)},
    "rag": {"q1": {"answer": "Ann"}, "q2": {"answer": "in 1999"}, "q3": {"answer": "Roma"}},
}


def test_merge_uses_first_three_samples_and_scores_both_branches():
    out = merge_branch_outputs(questions(), RAW)
    assert out.columns.tolist() == MERGED_OUTPUT_COLUMNS
    assert out["qid"].tolist() == QIDS
    assert out["llm_final_answer"].tolist() == ["Ann", "1998", "Paris"]
    assert out["llm_f1"].tolist() == [1.0, 0.0, 0.0]
    assert out["rag_em"].tolist() == [1, 0, 1]
    assert json.loads(out["llm_answers"][0]) == RAW["llm"]["q1"]["samples"]
    assert out["self_confidence_score"].tolist() == [0.9, 0.5, 0.2]


def test_merged_table_builds_the_router_frame(tmp_path):
    path = tmp_path / "merged.csv"
    merge_branch_outputs(questions(), RAW).to_csv(path, index=False)
    merged = pd.read_csv(path, keep_default_na=False, dtype={"qid": str})
    frame = build_router_frame(merged, dict.fromkeys(QIDS, "test"))
    assert frame["y_benefit"].tolist() == [0, 1, 1]
    assert frame["llm_f1"].tolist() == merged["llm_f1"].tolist()


def test_load_job_rejects_missing_and_malformed_rows(tmp_path):
    path = tmp_path / "corpus_full_regen_llm_a.jsonl"
    path.write_text(json.dumps({"qid": "q1", "samples": ["a"] * 5}) + "\n", encoding="utf-8")
    assert set(load_job([path], "llm", {"q1"})) == {"q1"}
    with pytest.raises(ValueError):
        load_job([path], "llm", {"q1", "q2"})
    path.write_text(json.dumps({"qid": "q1", "samples": ["a"] * 3}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_job([path], "llm", {"q1"})


def test_every_raw_shard_requires_its_own_settings(tmp_path):
    from benerag.data.branches import check_generation_settings

    check = {"llm": {"num_return_sequences": 5}}
    for tag in ("s0of2", "s1of2"):
        (tmp_path / f"llm_{tag}.jsonl").touch()
    args = (tmp_path, check, ["eos"], "model", "revision")
    assert len(check_generation_settings(*args)) == 2
    settings = {
        "job": "llm",
        "generate_kwargs": check["llm"],
        "model": "model",
        "revision": "revision",
        "eos_tokens": ["eos"],
    }
    (tmp_path / "generation_settings_llm_s0of2.json").write_text(json.dumps(settings))
    problems = check_generation_settings(*args)
    assert len(problems) == 1 and "llm_s1of2" in problems[0]
    (tmp_path / "generation_settings_llm_s1of2.json").write_text(json.dumps(settings))
    assert check_generation_settings(*args) == []
