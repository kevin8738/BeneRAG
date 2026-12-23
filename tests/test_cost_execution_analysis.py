import numpy as np
import pandas as pd
import pytest

from benerag.cost import execution_analysis as ea


def _records(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for method, rr, base in (
        ("benerag_par", 0.6, 0.7),
        ("always_rag", 1.0, 0.3),
        ("qb", 0.65, 0.3),
        ("benerag_seq", 0.6, 1.1),
    ):
        for i in range(n):
            calls = [{"stage": "x", "n_seq": 1, "input_tokens": 100 + i, "output_tokens": 5}]
            rows.append(
                {
                    "qid": f"q{i}",
                    "method": method,
                    "answer": "paris" if i % 2 else "rome",
                    "did_retrieve": bool(rng.random() < rr),
                    "latency_s": base + 0.01 * rng.random(),
                    "stages_s": {"answer_generation": 0.1},
                    "calls": calls,
                    "input_tokens": 100 + i,
                    "output_tokens": 5,
                    "c_tok": 0.25 * (100 + i) + 5,
                    "info": {},
                    "error": None,
                }
            )
    return pd.DataFrame(rows)


GOLDS = {f"q{i}": ["Paris"] for i in range(40)}


def test_score_records_failed_execution_scores_zero():
    records = _records()
    records.loc[0, "error"] = "RuntimeError()"
    scored = ea.score_records(records, GOLDS)
    assert scored.loc[0, "f1"] == 0.0 and scored.loc[1, "f1"] == 1.0


def test_summary_fields():
    summary = ea.summarize(ea.score_records(_records(), GOLDS))
    s = summary["always_rag"]
    assert s["n"] == 40 and s["errors"] == 0 and s["RR"] == 1.0 and s["F1"] == 0.5
    assert s["p50_ms"] == pytest.approx(np.percentile(_records().query("method == 'always_rag'").latency_s, 50) * 1000)
    assert s["mean_c_tok"] == pytest.approx(np.mean([0.25 * (100 + i) + 5 for i in range(40)]))
    assert set(s) == {"n", "errors", "F1", "RR", "mean_latency_s", "p50_ms", "p95_ms", "mean_c_tok"}


def test_paired_difference_mean_and_interval():
    records = ea.score_records(_records(), GOLDS)
    paired = ea.paired_difference(records, "always_rag")
    ref = records[records.method == "benerag_par"].set_index("qid")
    alt = records[records.method == "always_rag"].set_index("qid").loc[ref.index]
    expected = ((ref.latency_s.to_numpy() - alt.latency_s.to_numpy()) * 1000).mean()
    assert paired["latency_ms"]["diff"] == pytest.approx(expected)
    low, high = paired["latency_ms"]["ci95"]
    assert low <= paired["latency_ms"]["diff"] <= high
    assert paired["F1"]["diff"] == 0.0


def test_repetition_summary_and_ratios():
    reps = {
        "rep1": {"qb": {"mean_latency_s": 0.30, "F1": 0.5, "RR": 0.6, "mean_c_tok": 100.0}},
        "rep2": {"qb": {"mean_latency_s": 0.32, "F1": 0.5, "RR": 0.6, "mean_c_tok": 100.0}},
    }
    spread = ea.repetition_summary(reps)["qb"]
    assert (spread["min_s"], spread["max_s"], spread["n_reps"]) == (0.30, 0.32, 2)
    assert spread["F1_identical_across_reps"] and spread["mean_c_tok_identical_across_reps"]
    methods = {
        "benerag_par": {"mean_latency_s": 0.69, "RR": 0.636, "p50_ms": 640.0, "p95_ms": 1160.0},
        "qb": {"mean_latency_s": 0.30},
        "always_rag": {"mean_latency_s": 0.28},
        "benerag_seq": {"mean_latency_s": 1.10, "p50_ms": 1000.0, "p95_ms": 1940.0},
    }
    ratios = ea.latency_ratios(methods)
    assert ratios["benerag_par_over_qb_latency"] == pytest.approx(2.3)
    assert ratios["retrieval_call_reduction_vs_always_rag"] == pytest.approx(0.364)
    assert ratios["par_vs_seq_mean_reduction"] == pytest.approx(1 - 0.69 / 1.10)


def test_table16_marks_selfrag_token_difference_as_omitted():
    methods = {
        m: {"F1": 0.5, "RR": 0.5, "mean_c_tok": 1.0, "mean_latency_s": 1.0, "p50_ms": 1.0, "p95_ms": 1.0}
        for m in ("benerag_par", "selfrag")
    }
    paired = {"selfrag": {k: {"diff": 0.1, "ci95": [0.0, 0.2]} for k in ("F1", "latency_ms", "c_tok")}}
    text = ea.table16_markdown(methods, paired)
    assert "| Self-RAG | +0.1000 [+0.0000, +0.2000] | +0.1 [+0.0, +0.2] | --- |" in text
