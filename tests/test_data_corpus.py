import numpy as np
import pandas as pd
import pytest

from benerag.data.corpus import (
    dataset_composition,
    read_source_questions,
    read_split_labels,
    source_inputs,
    split_rows,
    stratified_split,
    write_split,
)
from benerag.data.suite import assemble_suite_table, chunk_bounds, suite_inputs
from benerag.data.target_inputs import question_sets


def source_table(path):
    table = pd.DataFrame(
        {
            "qid": ["s1", "0012", "h1"],
            "dataset": ["squad_v1", "squad_v1", "hotpot_qa"],
            "question": ["NaN", "", "Q?"],
            "gold_answers": ["['x']", "['null']", "['y']"],
            "source_document": ["D1", "D1", "D2"],
        }
    )
    table.to_csv(path, index=False)
    return table


def test_source_questions_are_read_verbatim(tmp_path):
    table = source_table(tmp_path / "q.csv")
    read = read_source_questions(tmp_path / "q.csv")
    assert read.equals(table)
    assert read_source_questions(tmp_path / "q.csv", ["question", "qid"]).columns.tolist() == ["question", "qid"]


def test_split_labels_keep_qids_and_ignore_unrelated_columns(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("y_benefit,unused,qid\n1,x,003\n0,y,001\n", encoding="utf-8")
    labels = read_split_labels(path)
    assert list(labels.columns) == ["qid", "y_benefit"]
    assert labels.to_dict("list") == {"qid": ["003", "001"], "y_benefit": [1, 0]}


def test_split_rows_keep_corpus_order_and_need_every_split_question(tmp_path):
    table = source_table(tmp_path / "q.csv")
    rows = split_rows(table, {"h1": "test", "s1": "train"})
    assert rows["qid"].tolist() == ["s1", "h1"] and rows["split"].tolist() == ["train", "test"]
    with pytest.raises(ValueError):
        split_rows(table, {"zz": "test"})
    inputs = source_inputs(table, {"h1": "test", "s1": "train"}, {"s1": "c1", "h1": "c2"})
    assert inputs.columns.tolist() == ["qid", "dataset", "question", "context"]
    assert inputs["context"].tolist() == ["c1", "c2"]


def test_stratified_split_sizes_and_qid_order(tmp_path):
    rng = np.random.default_rng(0)
    labels = pd.DataFrame({"qid": [f"q{i:04d}" for i in range(1000)][::-1], "y_benefit": rng.integers(0, 2, 1000)})
    split = stratified_split(labels, test_size=100)
    assert split["split"].value_counts().to_dict() == {"train": 640, "val": 160, "test": 100}
    assert split["qid"].tolist() == sorted(split["qid"])
    assert split.equals(stratified_split(labels, test_size=100))
    path = write_split(tmp_path / "split.csv", split)
    assert path.read_bytes().startswith(b"qid,split\nq") and b"\r" not in path.read_bytes()
    assert pd.read_csv(path, dtype=str).equals(split)


def test_dataset_composition_rows():
    frame = pd.DataFrame(
        {
            "split": ["test"] * 4 + ["train"],
            "y_benefit": [1, 0, 1, 0, 1],
            "dataset": ["squad_v1", "squad_v1", "hotpot_qa", "adversarial_qa", "squad_v1"],
        }
    )
    table = dataset_composition(frame).set_index("dataset")
    assert table.index.tolist() == ["squad_v1", "hotpot_qa", "adversarial_qa", "pooled"]
    assert table.loc["squad_v1", "positive_benefit_rate"] == 0.5
    assert table.loc["pooled", "n"] == 4


def test_target_question_sets_draw_from_split_order(monkeypatch):
    from benerag.data import target_inputs

    monkeypatch.setattr(target_inputs, "DRAWN_SETS", {"train_10k": ("train", 5), "val_2k": ("val", 2)})
    split = pd.DataFrame({"qid": [f"q{i}" for i in range(30)], "split": ["train"] * 20 + ["val"] * 5 + ["test"] * 5})
    sets = question_sets(split)
    assert sets["test"] == [f"q{i}" for i in range(25, 30)]
    drawn = np.random.default_rng(42).choice(20, size=5, replace=False)
    assert sets["train_10k"] == [f"q{i}" for i in drawn]
    assert set(sets["val_2k"]) <= {f"q{i}" for i in range(20, 25)}


def test_suite_helpers():
    questions = pd.DataFrame(
        {
            "qid": ["a", "b"],
            "dataset": ["nq", "nq"],
            "question": ["Q1", "Q2"],
            "gold_answers": ['["x"]', '["y", "z"]'],
            "document_sha256": ["d1", "d2"],
        }
    )
    inputs = suite_inputs(questions, {"a": "c1", "b": "c2"})
    assert inputs["context"].tolist() == ["c1", "c2"]
    assert chunk_bounds(5001) == {0: (0, 2500), 1: (2500, 5000), 2: (5000, 5001)}
    table = assemble_suite_table(
        questions,
        {"a": {"samples": ["x"] * 5}, "b": {"samples": ["w"] * 5}},
        {"a": {"self_confidence_score": 0.7}, "b": {"self_confidence_score": 0.1}},
        {"a": {"answer": "x"}, "b": {"answer": "z"}},
    )
    assert table["gold_answers"].tolist() == ["['x']", "['y', 'z']"]
    assert table["rag_f1"].tolist() == [1.0, 1.0]
