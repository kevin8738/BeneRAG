import numpy as np
import pandas as pd
import pytest

from benerag.analysis.error_taxonomy import (
    CONFLICT,
    EXACT_ROWS,
    EXPRESSION,
    MISSING,
    POOR,
    REASON,
    RECALL,
    CaseArrays,
    assign_categories,
    case_rows,
    document_chunks,
    exact_contributions,
    largest_positive_contribution,
    taxonomy,
)


def _items():
    """Six questions covering each rule (gold alias 'paris' unless noted)."""
    base = {"dataset": "d", "gold": ["paris"]}
    return [
        {**base, "qid": "harm_expr", "samples": ["Paris"] * 5, "y0": 1.0, "y1": 2 / 3, "a1": "paris france"},
        {**base, "qid": "harm_poor", "samples": ["Paris"] * 5, "y0": 1.0, "y1": 0.0, "a1": "lyon"},
        {**base, "qid": "harm_conf", "samples": ["Paris"] * 5, "y0": 1.0, "y1": 0.0, "a1": "rome"},
        {**base, "qid": "harm_reas", "samples": ["Paris"] * 5, "y0": 1.0, "y1": 0.0, "a1": "nice"},
        {**base, "qid": "miss_know", "samples": ["oslo"] * 5, "y0": 0.0, "y1": 1.0, "a1": "paris"},
        {
            **base,
            "qid": "miss_recall",
            "samples": ["oslo", "bern", "oslo", "paris", "x"],
            "y0": 0.0,
            "y1": 1.0,
            "a1": "paris",
        },
    ]


CONTEXTS = {
    "harm_expr": "paris",
    "harm_poor": "lyon",
    "harm_conf": "paris rome",
    "harm_reas": "paris",
    "miss_know": "paris",
    "miss_recall": "paris",
}
PROVENANCE = {
    "harm_expr": [(True, "paris")],
    "harm_poor": [(True, "lyon")],
    "harm_conf": [(True, "paris"), (False, "rome")],
    "harm_reas": [(True, "paris")],
}


def test_case_rows_and_rule_order():
    cases, err = case_rows(_items(), CONTEXTS)
    assert err == 0.0
    assert cases.n_samples_correct.tolist() == [5, 5, 5, 5, 0, 1]
    assert cases.artifact_proxy.tolist() == [True, False, False, False, False, False]
    use = np.array([1, 1, 1, 1, 0, 0], bool)
    result, out = taxonomy(cases, PROVENANCE, use, np.arange(6, dtype=float))
    assert out.harmful_cat.tolist()[:4] == [EXPRESSION, POOR, CONFLICT, REASON]
    assert out.missed_cat.tolist()[4:] == [MISSING, RECALL]
    assert result["distributions"]["router"]["harmful_total"] == 4
    assert result["eligible"]["knowledge_gap_0of5"] == 1


def test_contributions_partition_the_total_difference():
    rng = np.random.default_rng(3)
    n = 200
    y0, y1 = rng.choice([0.0, 0.5, 1.0], n), rng.choice([0.0, 0.03, 0.5, 1.0], n)
    cases = pd.DataFrame(
        {
            "qid": [f"q{i}" for i in range(n)],
            "dataset": rng.choice(["a", "b"], n),
            "y0": y0,
            "y1": y1,
            "a0": "x",
            "a1": "y",
            "n_samples_correct": rng.integers(0, 6, n),
            "n_correct_first3": 0,
            "ctx_has_gold": rng.random(n) > 0.5,
            "artifact_proxy": rng.random(n) > 0.8,
            "a1_short_answer": False,
        }
    )
    provenance = {q: [(True, "z")] for q in cases.qid}
    result, out = taxonomy(cases, provenance, rng.random(n) > 0.5, rng.random(n))
    contributions = dict(zip([r[0] for r in EXACT_ROWS], exact_contributions(out), strict=True))
    parts = contributions["Missed subtotal"] + contributions["Harmful subtotal"] + contributions["Sub-margin skip term"]
    assert abs(parts - contributions["Total dF1"]) < 1e-12
    assert abs(contributions["Sub-margin skip term"] - result["sub_margin_exact"]) < 1e-15
    assert isinstance(largest_positive_contribution(result), str)


def test_assign_categories_splits_missing_knowledge_by_alias():
    arrays = CaseArrays(
        y0=np.zeros(2),
        y1=np.ones(2),
        gold_ctx=np.array([True, False]),
        short=np.zeros(2, bool),
        n_correct=np.zeros(2, int),
        follows=np.zeros(2, bool),
        artifact=np.zeros(2, bool),
    )
    labels = assign_categories(arrays)
    assert labels["missed_fine"].tolist() == [
        "missing_knowledge_alias_in_context",
        "missing_knowledge_alias_not_in_context",
    ]


def test_document_chunks_paragraphs_and_windows():
    assert document_chunks("") == []
    assert document_chunks("One. Two.\n\nThree") == ["One.", "Two.", "Three"]
    long = "x" * 900
    assert [len(c) for c in document_chunks(long)] == [420, 420, 340]


def test_displayed_chunks_marks_own_document():
    pytest.importorskip("rank_bm25")
    from benerag.analysis.error_taxonomy import displayed_chunks
    from benerag.data.distractors import dataset_pool

    pool = dataset_pool(["alpha beta gamma.", "delta epsilon zeta.", "eta theta iota."])
    context, shown = displayed_chunks(pool, "alpha beta", "alpha beta gamma.")
    assert context.startswith("alpha beta gamma.")
    assert shown[0] == (True, "alpha beta gamma.")
    assert all(not own for own, _ in shown[1:])


def test_generator_spec_reads_score_pairs_and_keeps_branch_rows_in_qid_order(tmp_path):
    from benerag.analysis.error_taxonomy import GeneratorSpec, generator_items

    path = tmp_path / "answers.csv"
    pd.DataFrame(
        {
            "qid": ["002", "001"],
            "dataset": ["d", "d"],
            "question": ["city", "name"],
            "gold_answers": ['["Paris"]', '["Ada"]'],
            "llm_answers": ['["Paris"]', '["Ada"]'],
            "rag_answer": ["Lyon", "Ada"],
            "llm_f1": [1.0, 1.0],
            "rag_f1": [0.0, 1.0],
        }
    ).to_csv(path, index=False)
    spec = GeneratorSpec.from_dict(
        "source",
        {
            "scores": ["scores.csv", "router"],
            "fc_scores": ["scores.csv", "fc"],
            "branch_table": str(path),
            "unknown": "ignored",
        },
    )
    assert spec.scores == ("scores.csv", "router") and spec.fc_scores == ("scores.csv", "fc")
    items = generator_items(spec, ["001", "002"])
    assert [(r["qid"], r["samples"], r["y1"]) for r in items] == [("001", ["Ada"], 1.0), ("002", ["Paris"], 0.0)]
