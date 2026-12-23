import json

import numpy as np
import pandas as pd
import pytest

from benerag.generation.api import Reply, api_record
from benerag.generation.prompts import CONFIDENCE_USER, job_prompt
from benerag.transfer.scoring import read_score_column, write_score_file
from benerag.transfer.targets import (
    TARGET_FRAME_COLUMNS,
    TARGETS,
    SourceQuestions,
    build_target_frame,
    canonical_qids,
    observation_frame,
)

QUESTIONS = SourceQuestions(
    {"q1": "Who?", "q2": "When?"},
    {"q1": "['Ann']", "q2": "['1990', 'nineteen ninety']"},
    {"q1": "squad", "q2": "hotpotqa"},
)


def test_canonical_qids_keep_file_order(tmp_path):
    path = tmp_path / "split.csv"
    pd.DataFrame({"qid": ["c", "a", "b", "d"], "split": ["test", "val", "test", "train"]}).to_csv(path, index=False)
    assert canonical_qids(path, "test") == ["c", "b"]


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_observation_frame(tmp_path):
    _write_jsonl(
        tmp_path / "llm.jsonl",
        [{"qid": "q1", "samples": ["Bob", "Ann", "ann"]}, {"qid": "q2", "samples": ["1990", "1991", "1992"]}],
    )
    _write_jsonl(tmp_path / "conf.jsonl", [{"qid": "q1", "raw": "Confidence: 0.3"}, {"qid": "q2", "raw": "unsure"}])
    _write_jsonl(tmp_path / "rag.jsonl", [{"qid": "q1", "answer": "Bob"}, {"qid": "q2", "answer": "1990"}])
    files = {job: [tmp_path / f"{job}.jsonl"] for job in ("llm", "conf", "rag")}
    frame = observation_frame(["q2", "q1"], QUESTIONS, files)
    assert frame["qid"].tolist() == ["q2", "q1"] and frame.columns.tolist() == TARGET_FRAME_COLUMNS
    q1 = frame.set_index("qid").loc["q1"]
    assert q1["text"] == "Question: Who?\nSample 1: Bob\nSample 2: Ann\nSample 3: ann\nSelf-reported confidence: 0.3"
    assert (q1["dataset"], q1["llm_f1"], q1["rag_f1"]) == ("squad", 1.0, 0.0)
    q2 = frame.set_index("qid").loc["q2"]
    # A reply without a number in [0, 1] falls back to 0.5 (Appendix H.1).
    assert q2["text"].endswith("confidence: 0.5")
    with pytest.raises(ValueError):
        observation_frame(["q3"], QUESTIONS, files)


def test_target_layouts(tmp_path):
    observations, raw = tmp_path / "observations", tmp_path / "raw_qwen25_7b"
    observations.mkdir()
    raw.mkdir()
    assert TARGETS["claude"].output_files(observations)["conf"] == [observations / "claude_conf_requery.jsonl"]
    assert TARGETS["llama"].output_files(observations)["llm"] == [observations / "llama_llm.jsonl"]
    # Qwen2.5-7B-Instruct (Table 4 target): branch shards with five samples, of which the router reads the first three.
    _write_jsonl(raw / "llm_s0of2.jsonl", [{"qid": "q1", "samples": ["Ann", "Bob", "Bob", "Ann", "Ann"]}])
    _write_jsonl(raw / "llm_s1of2.jsonl", [{"qid": "q2", "samples": ["1990", "1990", "x", "y", "z"]}])
    _write_jsonl(
        raw / "conf_all.jsonl",
        [
            {"qid": "q1", "raw": "0.9", "self_confidence_score": 0.9},
            {"qid": "q2", "raw": "1", "self_confidence_score": 1.0},
        ],
    )
    _write_jsonl(raw / "rag_all.jsonl", [{"qid": "q1", "answer": "Ann"}, {"qid": "q2", "answer": "1991"}])
    (raw / "generation_settings_llm_s0of2.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in TARGETS["qwen25"].output_files(raw)["llm"]] == ["llm_s0of2.jsonl", "llm_s1of2.jsonl"]
    frame = build_target_frame(
        TARGETS["qwen25"], ["q1", "q2"], QUESTIONS, {"observations": observations, "branches": raw}
    ).set_index("qid")
    assert frame.loc["q1", "text"].splitlines()[1:] == [
        "Sample 1: Ann",
        "Sample 2: Bob",
        "Sample 3: Bob",
        "Self-reported confidence: 0.9",
    ]
    assert (frame.loc["q1", "llm_f1"], frame.loc["q1", "rag_f1"]) == (0.0, 1.0)
    assert frame.loc["q2", "text"].endswith("confidence: 1.0") and frame.loc["q2", "llm_f1"] == 1.0


def test_score_files_round_trip(tmp_path):
    path = tmp_path / "t.csv"
    write_score_file(path, ["a", "b"], {"benerag": [0.25, 0.75]})
    write_score_file(path, ["a", "b"], {"fc": [0.5, 0.125]})
    assert read_score_column(path, "fc", ["b", "a"]).tolist() == [0.125, 0.5]
    with pytest.raises(ValueError):
        write_score_file(path, ["b", "a"], {"fb": [0.0, 0.0]})


@pytest.mark.parametrize("invalid", [np.array(0.5), np.array([0.5]), np.array([[0.5], [0.25]])])
def test_score_file_requires_one_score_per_question(tmp_path, invalid):
    path = tmp_path / "scores.csv"
    write_score_file(path, ["a", "b"], {"benerag": [0.25, 0.75]})
    original = path.read_bytes()
    with pytest.raises(ValueError, match="one score per question"):
        write_score_file(path, ["a", "b"], {"fc": invalid})
    assert path.read_bytes() == original


def test_api_prompts_and_records():
    system, user = job_prompt("conf", "Who?", "Ann")
    assert user == "Question: Who?Answer: Ann\nConfidence:" == CONFIDENCE_USER.format(question="Who?", answer="Ann")
    assert system.startswith("Output only a number")
    assert job_prompt("rag", "Who?", "ctx")[1] == "Context:\nctx\n\nQuestion: Who?\nAnswer:"
    record = api_record("llm", "q", [Reply("Bob"), Reply("ann"), Reply("Ann")])
    assert record == {"qid": "q", "answer": "ann", "samples": ["Bob", "ann", "Ann"]}
    assert api_record("conf", "q", [Reply("0.9", "end_turn")]) == {"qid": "q", "raw": "0.9"}
    requery = api_record("conf_requery", "q", [Reply("0.9", "end_turn", "m", 45, 2)])
    assert requery == {
        "qid": "q",
        "raw": "0.9",
        "stop_reason": "end_turn",
        "model": "m",
        "input_tokens": 45,
        "output_tokens": 2,
    }
