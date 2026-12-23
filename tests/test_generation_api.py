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
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--generator",
            "gpt41",
            "--job",
            "llm",
            "--out",
            str(tmp_path / "llm.jsonl"),
            "--confirm-api",
            *options,
        ],
    )
    generator = Mock(requests={"llm": object()})
    monkeypatch.setattr(cli, "BACKENDS", {"openai": generator})
    monkeypatch.setattr(cli, "read_inputs", lambda _: pd.DataFrame({"set": ["test"], "qid": ["a"]}))
    run = Mock(return_value=1)
    monkeypatch.setattr(cli, "run_api_job", run)
    with pytest.raises(SystemExit, match=reason):
        cli.main()
    if options:
        run.assert_not_called()


def test_api_retry_only_requests_missing_rows_and_refuses_different_contexts(tmp_path):
    from benerag.generation.api import OPENAI_REQUESTS, Reply

    generator = Mock(requests=OPENAI_REQUESTS, model="fixture")
    generator.replies.side_effect = [[Reply("a")], RuntimeError("retry later"), [Reply("b")]]
    rows = [{"qid": q, "question": "Who?"} for q in ("a", "b")]
    path = tmp_path / "answer.jsonl"
    extra = {"a": "one", "b": "two"}
    assert run_api_job(generator, "rag", rows, extra, path, workers=1) == 1
    assert run_api_job(generator, "rag", rows, extra, path, workers=1) == 0
    assert generator.replies.call_count == 3
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="resume"):
        run_api_job(generator, "rag", rows, dict(extra, a="changed"), path, workers=1)
    generator.model = "replacement"
    with pytest.raises(ValueError, match="resume"):
        run_api_job(generator, "rag", rows, extra, path, workers=1)
    assert generator.replies.call_count == 3
    assert path.read_bytes() == saved


def test_limited_api_confidence_uses_matching_samples_or_originals(tmp_path, monkeypatch):
    from argparse import Namespace

    monkeypatch.setenv("BENERAG_DATA", str(tmp_path))
    args = Namespace(generator="claude", job="conf_requery", limit=20, first_samples=[])
    directory = tmp_path / "targets" / "observations"
    directory.mkdir(parents=True)
    full = directory / "claude_llm.jsonl"
    full.touch()
    assert cli.first_sample_files(args) == [full]
    limited = directory / "checks" / "claude_llm_20.jsonl"
    limited.parent.mkdir()
    limited.touch()
    assert cli.first_sample_files(args) == [limited]
    assert cli.output_file(args) == directory / "checks" / "claude_conf_requery_20.jsonl"
