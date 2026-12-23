import json

import numpy as np
import pandas as pd
import pytest

from benerag.analysis.decisions import frozen_decisions
from benerag.analysis.sources import trigger_scores
from benerag.io import ScoreRegistry
from benerag.paths import run_stem
from benerag.router.frame import load_split
from tests.helpers import toy_frame, write_run


def test_run_stem():
    assert run_stem("benerag") == "benerag_s42"
    assert run_stem("benerag", 43, "txt-qs") == "benerag_txt-qs_s43"


def test_registry_default_and_map(tmp_path):
    frame = toy_frame()
    scores = np.linspace(0, 1, len(frame))
    write_run(tmp_path, "fb_s42", frame, scores)
    table = frame[["qid"]].assign(score_benefit=scores[::-1])
    table.to_csv(tmp_path / "table.csv", index=False)
    (tmp_path / "map.json").write_text(json.dumps({"fc_s42": {"val": "table.csv", "test": "table.csv",
                                                             "column": "score_benefit"}}))
    reg = ScoreRegistry.from_map(tmp_path / "map.json", tmp_path)
    test = frame[frame["split"] == "test"]
    np.testing.assert_allclose(reg.scores("fb_s42", "test", test["qid"]), scores[frame["split"] == "test"])
    np.testing.assert_allclose(reg.scores("fc_s42", "test", test["qid"][::-1]),
                               scores[::-1][frame["split"] == "test"][::-1])


def test_load_split_and_split_map(tmp_path):
    frame = toy_frame()
    frame.to_parquet(tmp_path / "frame.parquet")
    val = load_split(tmp_path / "frame.parquet", "val")
    assert len(val) == 40 and (val["split"] == "val").all()
    pd.DataFrame({"qid": frame["qid"], "split": ["test"] * 10 + ["val"] * 60}).to_csv(tmp_path / "map.csv", index=False)
    assert len(load_split(tmp_path / "frame.parquet", "test", split_map=tmp_path / "map.csv")) == 10


def test_triggers():
    frame = toy_frame()
    np.testing.assert_array_equal(trigger_scores("agreement", frame), frame["n_unique_answers"].to_numpy(float))
    np.testing.assert_array_equal(trigger_scores("confidence", frame), -frame["self_confidence_score"].to_numpy())
    with pytest.raises(KeyError):
        trigger_scores("unknown", frame)


def test_frozen_decisions_use_validation_tau(tmp_path):
    frame = toy_frame()
    scores = (frame["rag_f1"] - frame["llm_f1"]).to_numpy() * 0.4 + 0.5
    write_run(tmp_path, "benerag_s42", frame, scores)
    val, test = frame[frame["split"] == "val"], frame[frame["split"] == "test"]
    use, tau = frozen_decisions(ScoreRegistry(tmp_path), val, test)
    np.testing.assert_array_equal(use, scores[frame["split"] == "test"] > tau)
    assert 0.02 <= tau <= 0.94
