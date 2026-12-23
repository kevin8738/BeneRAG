"""Offline checks of training, saved input variants and prediction on the same observation."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from benerag.router import score, train
from benerag.router.predict import Observation, RouterPredictor
from benerag.router.serialize import restrict_text
from experiments.router import score_router, train_router


class TinyRouter(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.01))

    def forward(self, encoding):
        return self.weight * encoding["lengths"]


@pytest.fixture
def tiny_router(monkeypatch):
    seen = []

    def tokenize(texts, **kwargs):
        seen.extend(texts)
        return {"lengths": torch.tensor([len(t) for t in texts])}

    for module in (train, score):
        monkeypatch.setattr(module, "load_tokenizer", lambda encoder: tokenize)
        monkeypatch.setattr(module, "BenefitRouter", TinyRouter)
        monkeypatch.setattr(module, "make_deterministic", lambda seed: None)
    return seen


OBS = Observation("Q?", ["first", "second", "third"], 0.7)


@pytest.mark.parametrize(
    ("estimator", "override", "expected"),
    [
        ("benerag", None, "full"),
        ("benerag", "qs", "qs"),
        ("benerag", "samples", "samples"),
        ("qb", None, "question"),
        ("qb", "full", "full"),
    ],
)
def test_checkpoint_round_trip(tmp_path, tiny_router, estimator, override, expected):
    frame = pd.DataFrame(
        {"qid": ["a", "b", "c"], "split": ["train", "val", "test"], "llm_f1": 0.2, "rag_f1": 0.7, "text": OBS.text()}
    )
    path = tmp_path / "router.pt"
    result = train.train_router(frame, train.ESTIMATORS[estimator], text_variant=override, checkpoint_path=path)
    assert score.load_checkpoint(path)["text_variant"] == expected
    np.testing.assert_array_equal(score.score_checkpoint(path, [OBS.text()]), result.test_scores)
    np.testing.assert_array_equal(RouterPredictor(path).scores([OBS]), result.test_scores)
    assert set(tiny_router) == {restrict_text(OBS.text(), expected)}


@pytest.mark.parametrize(
    ("name", "override", "expected"),
    [
        ("qb_s42", None, "question"),
        ("qc_s42", None, "question"),
        ("benerag_s42", None, "full"),
        ("renamed", "question", "question"),
        ("qb_s42", "full", "full"),
    ],
)
def test_rescore_legacy_checkpoint(tmp_path, monkeypatch, tiny_router, name, override, expected):
    path = tmp_path / f"{name}.pt"
    torch.save({"state_dict": TinyRouter("tiny").state_dict(), "encoder": "tiny", "max_len": 256}, path)
    frame, out = tmp_path / "frame.csv", tmp_path / "scores.csv"
    pd.DataFrame({"qid": ["a"], "split": ["test"], "text": [OBS.text()]}).to_csv(frame, index=False)
    args = ["score_router", "--ckpt", str(path), "--frame", str(frame), "--out", str(out)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", args + (["--text-variant", override] if override else []))
    score_router.main()
    assert json.loads(out.with_suffix(".json").read_text())["text_variant"] == expected
    assert tiny_router == [restrict_text(OBS.text(), expected)]


def test_train_cli_protects_existing_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("BENERAG_OUTPUTS", str(tmp_path))
    path = tmp_path / "router/checkpoints/qb_test_s42.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"previous run")
    monkeypatch.setattr(sys, "argv", ["train_router", "--estimator", "qb", "--tag", "test", "--save-ckpt"])
    with pytest.raises(SystemExit, match="qb_test_s42.pt"):
        train_router.main()
    assert path.read_bytes() == b"previous run"


def test_reduced_input_cannot_silently_drop_required_fields(tmp_path, tiny_router):
    path = tmp_path / "router.pt"
    torch.save(
        {"state_dict": TinyRouter("tiny").state_dict(), "encoder": "tiny", "max_len": 256, "text_variant": "qs"}, path
    )
    with pytest.raises(ValueError, match="Sample"):
        score.score_checkpoint(path, ["Question: no samples"])
    assert not tiny_router


def test_checkpoint_metadata_precedes_legacy_name_and_invalid_variants_fail(tmp_path, tiny_router):
    path = tmp_path / "qb_s42.pt"
    payload = {"state_dict": TinyRouter("tiny").state_dict(), "encoder": "tiny", "max_len": 256, "estimator": "fb"}
    torch.save(payload, path)
    assert RouterPredictor(path).text_variant == "full"
    torch.save({**payload, "text_variant": "qs"}, path)
    assert RouterPredictor(path).text_variant == "qs"
    torch.save({**payload, "text_variant": "unknown"}, path)
    with pytest.raises(ValueError, match="unknown"):
        RouterPredictor(path)
