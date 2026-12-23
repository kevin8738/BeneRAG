import json
from argparse import Namespace

import pandas as pd
import pytest

from benerag.generation.hf import Shard, drop_incomplete_units, merge_outputs, seeding_units
from benerag.generation.prompts import job_prompt
from benerag.generation.records import conf_record, final_answer, job_records, split_samples
from experiments.generation.generate_api_observations import output_file
from experiments.generation.generate_branches import EXTRA_SOURCES, default_output

ROWS = pd.DataFrame({"qid": [f"q{i}" for i in range(7)], "question": ["Q"] * 7})


def test_suite_confidence_uses_the_first_sample_from_its_own_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("BENERAG_DATA", str(tmp_path))
    canonical = tmp_path / "branches" / "raw"
    canonical.mkdir(parents=True)
    (canonical / "llm_all.jsonl").write_text('{"qid": "q0", "samples": ["canonical"]}\n', encoding="utf-8")
    suite = tmp_path / "transfer" / "suite" / "nq"
    suite.mkdir(parents=True)
    (suite / "llm.jsonl").write_text('{"qid": "q0", "samples": ["suite"]}\n', encoding="utf-8")
    args = Namespace(generator="qwen35_9b", inputs=suite / "inputs.parquet", out=suite / "conf.jsonl", first_samples=[])
    assert EXTRA_SOURCES["conf"](ROWS.head(1), args) == {"q0": "suite"}
    args.inputs = args.out = None
    assert EXTRA_SOURCES["conf"](ROWS.head(1), args) == {"q0": "canonical"}


def test_confidence_rejects_missing_but_allows_empty_first_sample():
    with pytest.raises(ValueError, match="first sample"):
        job_prompt("conf", "Who?", None)
    assert job_prompt("conf", "Who?", "")[1] == "Question: Who?Answer: \nConfidence:"


def test_greedy_checks_do_not_reuse_or_truncate_original_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("BENERAG_DATA", str(tmp_path))
    directory = tmp_path / "targets" / "observations"
    assert default_output("phi", "rag", 42, Shard()) == directory / "phi_rag.jsonl"
    assert default_output("phi", "rag", 42, Shard(), limit=500) == directory / "checks" / "phi_rag_500.jsonl"
    args = Namespace(generator="gpt41", job="rag", limit=None)
    assert output_file(args) == directory / "gpt41_rag.jsonl"
    args.limit = 200
    assert output_file(args) == directory / "checks" / "gpt41_rag_200.jsonl"


def test_chunk_seeding_units_and_chunk_sharding():
    units = seeding_units(ROWS, "chunk", Shard(), chunk_rows=3)
    assert [(u.chunk, u.seed, len(u.rows)) for u in units] == [(0, 42, 3), (1, 43, 3), (2, 44, 1)]
    shard = seeding_units(ROWS, "chunk", Shard.parse("1/2"), chunk_rows=3)
    assert [u.chunk for u in shard] == [1]


def test_process_seeding_shards_by_row_index():
    (unit,) = seeding_units(ROWS, "process", Shard.parse("0/2"), seed=43)
    assert unit.rows["qid"].tolist() == ["q0", "q2", "q4", "q6"] and unit.seed == 43 and unit.chunk is None
    assert Shard.parse("0/1").tag == "all" and Shard.parse("1/3").tag == "s1of3"
    with pytest.raises(ValueError):
        Shard.parse("3/3")


def test_incomplete_units_are_removed_and_regenerated(tmp_path):
    units = seeding_units(ROWS, "chunk", Shard(), chunk_rows=3)
    path = tmp_path / "out.jsonl"
    path.write_text("".join(json.dumps({"qid": q}) + "\n" for q in ["q0", "q1", "q2", "q3"]), encoding="utf-8")
    todo = drop_incomplete_units(path, units)
    assert [u.chunk for u in todo] == [1, 2]
    assert [json.loads(line)["qid"] for line in path.read_text(encoding="utf-8").splitlines()] == ["q0", "q1", "q2"]


def test_records_and_merge(tmp_path):
    texts = [" a ", "b", "A", "x", "y", "x"]
    records = job_records("llm", ["q1", "q2"], texts, 3)
    assert records[0] == {"qid": "q1", "answer": "a", "samples": ["a", "b", "A"]}
    assert split_samples(texts, 2, 3)[1] == ["x", "y", "x"]
    assert final_answer(["b", "a", "a", "b", "b"]) == "a"
    assert conf_record("q", " 0.9\n") == {"qid": "q", "raw": "0.9", "self_confidence_score": 0.9}
    assert conf_record("q", "high", parse=None) == {"qid": "q", "raw": "high"}
    assert job_records("rag", ["q"], [" Rome "], 1) == [{"qid": "q", "answer": "Rome"}]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"qid": "q2"}) + "\n", encoding="utf-8")
    b.write_text(json.dumps({"qid": "q1"}) + "\n", encoding="utf-8")
    assert [r["qid"] for r in merge_outputs([a, b], ["q1", "q2"])] == ["q1", "q2"]
    with pytest.raises(ValueError):
        merge_outputs([a], ["q1", "q2"])
