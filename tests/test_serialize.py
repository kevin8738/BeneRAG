import json

import pandas as pd

from benerag.router.frame import build_router_frame
from benerag.router.serialize import restrict_text, serialize_observation

FULL = (
    "Question: Who wrote Hamlet?\nSample 1: Shakespeare\nSample 2: William Shakespeare\n"
    "Sample 3: Shakespeare.\nSelf-reported confidence: 0.9"
)


def test_full_observation_text():
    text = serialize_observation("Who wrote Hamlet?", ["Shakespeare", "William Shakespeare", "Shakespeare."], 0.9)
    assert text == FULL


def test_missing_and_integer_like_confidence():
    assert serialize_observation("q", ["a"], None).endswith("Self-reported confidence: None")
    assert serialize_observation("q", ["a"], 1.0).endswith("Self-reported confidence: 1.0")


def test_reduced_inputs():
    assert restrict_text(FULL, "question") == "Question: Who wrote Hamlet?"
    assert restrict_text(FULL, "samples").count("\n") == 2
    assert restrict_text(FULL, "full") == FULL
    assert restrict_text(FULL, "qs") == FULL.rsplit("\n", 1)[0]


def test_line_filter_drops_continuation_lines():
    text = serialize_observation("first line\nsecond line", ["a\nb"], 0.5)
    assert restrict_text(text, "question") == "Question: first line"
    assert restrict_text(text, "qs") == "Question: first line\nSample 1: a"


def test_frame_row_from_merged_outputs():
    merged = pd.DataFrame(
        {
            "qid": ["q1", "q2"],
            "dataset": ["squad_v1", "squad_v1"],
            "question": ["Who wrote Hamlet?", "Capital of France?"],
            "llm_answers": [
                json.dumps(["Marlowe", "Shakespeare", "shakespeare", "x", "y"]),
                json.dumps(["Paris", "Lyon", "Rome"]),
            ],
            "gold_answers": ["['William Shakespeare']", "['Paris']"],
            "self_confidence_score": [0.8, ""],
            "rag_f1": [1.0, 1.0],
            "rag_em": [1, 1],
        }
    )
    frame = build_router_frame(merged, {"q1": "train", "q2": "test"})
    row = frame.iloc[0]
    assert row.text == (
        "Question: Who wrote Hamlet?\nSample 1: Marlowe\nSample 2: Shakespeare\n"
        "Sample 3: shakespeare\nSelf-reported confidence: 0.8"
    )
    assert row.llm_f1 == 2 * 0.5 / 1.5 and row.y_benefit == 1 and row.n_unique_answers == 2
    assert frame.iloc[1].text.endswith("Self-reported confidence: None")
    assert frame.iloc[1].llm_f1 == 1.0 and frame.iloc[1].y_benefit == 0
    assert list(frame.columns[:2]) == ["qid", "agreement_rate"] and frame.columns[-1] == "y_benefit"
