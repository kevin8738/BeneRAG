import numpy as np
import pandas as pd
import pytest

from benerag.baselines import adaptive_rag, skr
from benerag.router.frame import baseline_frame
from benerag.router.serialize import question_from_text


def test_skr_labels_cover_the_four_em_pairs():
    d = skr.build_labels(pd.DataFrame({"llm_em": [0, 0, 1, 1], "rag_em": [0, 1, 0, 1]}))
    assert d["discard"].tolist() == [True, False, False, False]
    assert d["skr_positive"].tolist() == [0, 0, 1, 1]


def test_skr_label_counts():
    train = skr.build_labels(pd.DataFrame({"llm_em": [0, 0, 1, 1, 0], "rag_em": [0, 1, 0, 1, 1]}))
    counts = skr.label_counts(train)
    assert counts == {"full_train": 5, "discarded": 1, "retained": 4, "positive_skip": 2, "negative_retrieve": 2}


def test_skr_rejects_non_binary_em():
    with pytest.raises(ValueError):
        skr.build_labels(pd.DataFrame({"llm_em": [0.5], "rag_em": [1.0]}))


def test_adaptive_rag_labels_and_selection():
    assert adaptive_rag.retrieve_labels([1.0, 0.0, 0.0]).tolist() == [0, 1, 1]
    assert adaptive_rag.select_epochs({15: 0.84, 20: 0.85, 25: 0.85}) == 20
    assert adaptive_rag.validation_accuracy(np.array([0.6, 0.4, 0.51]), np.array([1, 0, 0])) == pytest.approx(
        2 / 3, abs=1e-6
    )


def test_faithful_sample_order_and_size():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "qid": [f"q{i}" for i in range(60)],
            "split": ["train"] * 54 + ["val"] * 6,
            "dataset": rng.choice(["squad_v1", "hotpot_qa", "adversarial_qa"], 60),
        }
    )
    sample = adaptive_rag.sample_faithful(frame, n_per_dataset=5)
    assert len(sample) == 15
    assert sample["dataset"].tolist() == ["squad_v1"] * 5 + ["hotpot_qa"] * 5 + ["adversarial_qa"] * 5
    assert sample.equals(adaptive_rag.sample_faithful(frame, n_per_dataset=5))


def test_question_from_text():
    text = pd.Series(["Question: Who?\nSample 1: x", "Question: Question: a b\nSample 1: y"])
    assert question_from_text(text).tolist() == ["Who?", "Question: a b"]


def test_baseline_frame_checks_benefit_label():
    frame = pd.DataFrame(
        {
            "qid": ["1", "2"],
            "split": ["train", "val"],
            "llm_f1": [0.0, 0.6],
            "rag_f1": [1.0, 0.6],
            "y_benefit": [1, 0],
            "text": ["Question: A\nx", "Question: B\ny"],
        }
    )
    out = baseline_frame(frame)
    assert out["question"].tolist() == ["A", "B"] and out["y_cor"].tolist() == [1, 0]
    frame.loc[1, "y_benefit"] = 1
    with pytest.raises(ValueError):
        baseline_frame(frame)
