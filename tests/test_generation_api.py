"""The paid transfer jobs must stop on missing inputs or incomplete results."""

import sys
from unittest.mock import Mock

import pandas as pd
import pytest

from benerag.generation.api import run_api_job
from experiments.generation import generate_api_observations as cli


@pytest.mark.parametrize("job", ["conf", "conf_requery"])
def test_check_entire_batch_before_requesting_confidence(tmp_path, job):
    generator = Mock(requests={job: object()})
    rows = [{"qid": q, "question": "Who?"} for q in ("a", "b")]
    with pytest.raises(ValueError, match="first sample"):
        run_api_job(generator, job, rows, {"a": "one"}, tmp_path / "answers.jsonl", workers=1)
    generator.replies.assert_not_called()


@pytest.mark.parametrize(("options", "reason"), [([], "Failed rows: 1"), (["--limit", "0"], "2")])
def test_failed_or_invalid_batch_never_reports_success(tmp_path, monkeypatch, options, reason):
    monkeypatch.setattr(sys, "argv", ["generate", "--generator", "gpt41", "--job", "llm",
                                      "--out", str(tmp_path / "llm.jsonl"), "--confirm-api", *options])
    generator = Mock(requests={"llm": object()})
    monkeypatch.setattr(cli, "BACKENDS", {"openai": generator})
    monkeypatch.setattr(cli, "read_inputs", lambda _: pd.DataFrame({"set": ["test"], "qid": ["a"]}))
    run = Mock(return_value=1)
    monkeypatch.setattr(cli, "run_api_job", run)
    with pytest.raises(SystemExit, match=reason):
        cli.main()
    if options:
        run.assert_not_called()
