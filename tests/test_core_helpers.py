import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from benerag.cost.accounting import retrieval_rates, rowen_overhead
from benerag.data.branches import raw_files
from benerag.data.corpus import source_inputs
from benerag.io import (
    ScoreSource,
    append_records,
    expand_paths,
    read_branch_outputs,
    read_records,
    read_scores,
    read_table,
)
from benerag.metrics import weighted_mann_whitney
from benerag.policy import UCALL_GRID, rounded_threshold, router_threshold, select_threshold, source_threshold
from benerag.stats import (
    bootstrap_index_blocks,
    bootstrap_index_stream,
    bootstrap_means,
    per_draw_bootstrap_counts,
    per_draw_bootstrap_means,
)


def test_shared_stream_continues_across_subsets():
    rng = np.random.default_rng(42)
    first = list(bootstrap_index_stream(rng, 5, 300, 100))
    second = list(bootstrap_index_stream(rng, 7, 300, 100))
    joint = np.random.default_rng(42)
    assert all(np.array_equal(a, joint.integers(0, 5, size=(100, 5))) for a in first)
    assert all(np.array_equal(b, joint.integers(0, 7, size=(100, 7))) for b in second)
    assert all(np.array_equal(a, b) for a, b in zip(bootstrap_index_blocks(5, 300, 42, 100), first, strict=True))


def test_per_draw_bootstraps_match_their_loops():
    values = np.arange(10, dtype=float)
    rng = np.random.default_rng(3)
    expected = [values[rng.integers(0, 10, 10)].mean() for _ in range(50)]
    assert np.array_equal(per_draw_bootstrap_means(values, 50, np.random.default_rng(3)), expected)
    counts = per_draw_bootstrap_counts(10, 20, np.random.default_rng(3))
    assert counts.shape == (20, 10) and np.all(counts.sum(1) == 10)


def test_gather_reducer_equals_per_column_means():
    values = np.random.default_rng(0).random(37)
    blocks = np.concatenate([values[idx].mean(1) for idx in bootstrap_index_blocks(37, 1000, 42, 500)])
    assert np.array_equal(bootstrap_means(values, 1000, 42, 500, "gather")[:, 0], blocks)


def test_weighted_mann_whitney_gives_the_weighted_auroc():
    rng = np.random.default_rng(1)
    scores, labels = np.round(rng.random(60), 1), rng.integers(0, 2, 60)
    weights = rng.integers(0, 3, (4, 60)).astype(float)
    u, pairs = weighted_mann_whitney(scores, labels, weights)
    for row, auc in zip(weights.astype(int), u / pairs, strict=True):
        idx = np.repeat(np.arange(60), row)
        assert auc == pytest.approx(roc_auc_score(labels[idx], scores[idx]), abs=1e-12)


def test_thresholds(tmp_path):
    val_scores = np.linspace(0, 1, 40)
    llm, rag = np.zeros(40), (val_scores > 0.5).astype(float)
    tau = select_threshold(val_scores, llm, rag)
    assert rounded_threshold(val_scores, llm, rag) == round(tau, 2)
    assert router_threshold(0.3, "unused", "unused", "unused") == 0.3
    qids = [f"q{i}" for i in range(40)]
    pd.DataFrame({"qid": qids, "split": "val", "llm_f1": llm, "rag_f1": rag}).to_parquet(tmp_path / "f.parquet")
    pd.DataFrame({"qid": qids[::-1], "split": "val"}).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame({"qid": qids, "score": val_scores}).to_csv(tmp_path / "s.csv", index=False)
    assert source_threshold(tmp_path / "f.parquet", tmp_path / "split.csv", tmp_path / "s.csv") == tau
    assert tau in UCALL_GRID


def test_csv_selection_preserves_question_ids_empty_cells_and_score_order(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("qid,score,rag_answer,other\n002,0.4,,x\n001,0.6,NA,y\n", encoding="utf-8")
    rows = read_table(path, columns=["rag_answer", "qid"], keep_default_na=False)
    assert rows.to_dict("list") == {"qid": ["002", "001"], "rag_answer": ["", "NA"]}
    qids = ["001", "002"]
    np.testing.assert_array_equal(read_scores(path, qids), [0.6, 0.4])
    ordered = read_branch_outputs(path, qids, columns=["qid", "rag_answer"])
    assert ordered.to_dict("list") == {"qid": qids, "rag_answer": ["NA", ""]}


def test_score_source_and_records(tmp_path):
    source = ScoreSource.parse(f"F-B={tmp_path / 'fb_s42'}@score_benefit")
    assert source.test is not None
    assert source.name == "F-B" and source.column == "score_benefit" and source.test.name == "fb_s42_test.csv"
    path = tmp_path / "r.jsonl"
    append_records(path, [{"qid": 1, "x": 1}])
    path.write_text(path.read_text() + '{"qid": 2', encoding="utf-8")
    append_records(path, [{"qid": 1, "x": 2}, {"qid": 3, "x": 3}])
    assert read_records(expand_paths([tmp_path / "*.jsonl"])) == {"1": {"qid": 1, "x": 1}, "3": {"qid": 3, "x": 3}}


def test_source_inputs_keep_corpus_order():
    corpus = pd.DataFrame({"qid": ["c", "a", "b", "z"], "dataset": "d", "question": ["Q3", "Q1", "Q2", "Q9"]})
    inputs = source_inputs(corpus, {"a": "train", "b": "val", "c": "test"}, {"a": "A", "b": "B", "c": "C"})
    assert inputs["qid"].tolist() == ["c", "a", "b"] and inputs["context"].tolist() == ["C", "A", "B"]
    with pytest.raises(ValueError):
        source_inputs(corpus, {"a": "train", "q": "test"}, {"a": "A"})


def test_raw_files_match_job_shards_with_and_without_prefix(tmp_path):
    for name in ("llm_all.jsonl", "corpus_llm_a.jsonl", "conf_all.jsonl", "generation_settings_llm_all.json"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert [p.name for p in raw_files(tmp_path, "llm")] == ["corpus_llm_a.jsonl", "llm_all.jsonl"]


def test_cost_inputs_from_upstream_outputs():
    comparison = {
        "pooled": {
            m: {"rr": r} for m, r in (("Adaptive-RAG", 0.9413), ("SKR", 0.7654), ("SeaKR", 0.9474), ("Rowen", 0.7839))
        }
    }
    sample_count = {"rows": {"K=1": {"RR": 0.6731}, "K=3": {"RR": 0.5942}, "K=5": {"RR": 0.614}}}
    rates = retrieval_rates(comparison, sample_count)
    assert rates["BeneRAG (K=3)"] == 0.5942 and rates["Rowen"] == 0.7839 and len(rates) == 7
    assert rowen_overhead({"rowen_in_measured_all": 1.5, "rowen_out_measured_all": 2.5}) == (1.5, 2.5)
