import json

import numpy as np
import pandas as pd
import pytest

from benerag.io import sha256_file, write_json
from benerag.protocols.collect import merge_answers, protocol_frame, score_answers
from benerag.protocols.generation import run_spec
from benerag.protocols.inputs import CHUNK_ROWS


def write_chunk(parts, chunk, worker, inputs, records):
    settings = write_json(parts / f"generation_settings_{worker}.json", {**run_spec(inputs), "batch_size": 2})
    path = parts / f"rag_c{chunk:03d}_{worker}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    write_json(
        parts / f"done_c{chunk:03d}_{worker}.json",
        {"chunk": chunk, "worker": worker, "settings_sha256": sha256_file(settings), "sha256": sha256_file(path)},
    )


def test_merge_answers_in_input_order(tmp_path):
    inputs = pd.DataFrame(
        {
            "key": ["k1", "k2"],
            "qid": ["a", "b"],
            "question": ["q", "q"],
            "context": ["", ""],
            "split": ["test", "test"],
            "dataset": ["d", "d"],
        }
    )
    write_chunk(
        tmp_path,
        0,
        "w",
        inputs,
        [
            {"key": "k2", "answer": "B", "hit_max_new_tokens": False},
            {"key": "k1", "answer": "A", "hit_max_new_tokens": True},
        ],
    )
    merged = merge_answers(inputs, tmp_path)
    assert merged["answer"].tolist() == ["A", "B"]
    assert merged["hit_max_new_tokens"].tolist() == [True, False]
    (tmp_path / "rag_c000_w.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        merge_answers(inputs, tmp_path)
    assert CHUNK_ROWS == 2500


def test_score_answers_and_frame():
    gold = {"a": "['Paris']", "b": "['Berlin', 'berlin city']"}
    f1 = score_answers(["paris", "the berlin"], ["a", "b"], gold)
    assert f1[0] == 1.0 and 0 < f1[1] < 1
    base = pd.DataFrame(
        {
            "qid": ["a", "b", "c"],
            "split": ["train", "val", "test"],
            "llm_f1": [0.0, 1.0, 0.5],
            "rag_f1": [0.5, 0.5, 0.5],
            "rag_em": [0.0, 0.0, 0.0],
            "y_benefit": np.array([1, 0, 0], dtype=np.int64),
            "text": ["t"] * 3,
        }
    )
    answers = pd.DataFrame({"qid": ["a", "b"], "answer": ["paris", "nope"]})
    frame = protocol_frame(base, answers, gold)
    assert frame["qid"].tolist() == ["a", "b"]
    assert frame["rag_f1"].tolist() == [1.0, 0.0] and frame["y_benefit"].tolist() == [1, 0]
    assert frame["y_benefit"].dtype == base["y_benefit"].dtype and list(frame.columns) == list(base.columns)
