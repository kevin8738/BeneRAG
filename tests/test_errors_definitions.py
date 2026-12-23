import json

import numpy as np
import pandas as pd

from benerag.analysis.errors import (
    JUDGE_PROMPT,
    contains,
    error_labels,
    error_masks,
    failure_map_stats,
    is_short_answer,
    kappa,
    matched_count_mask,
    paired_cis,
    sample_error_cases,
    select_demo_cases,
    stratum_sensitivity,
    sufficiency_agreement,
)


def test_error_masks_follow_the_definitions():
    use = np.array([1, 1, 0, 0, 0], bool)
    y0 = np.array([1.0, 0.0, 0.0, 0.0, 0.5])
    y1 = np.array([0.0, 1.0, 1.0, 0.04, 0.5])
    harmful, missed = error_masks(use, y0, y1)
    assert harmful.tolist() == [True, False, False, False, False]
    assert missed.tolist() == [False, False, True, False, False]
    assert error_labels(use, y0, y1).tolist() == ["harmful", "", "missed", "", ""]


def test_matched_count_mask_takes_top_k_with_seeded_ties():
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    mask = matched_count_mask(scores, 2)
    assert mask.sum() == 2 and mask[0]
    assert np.array_equal(mask, matched_count_mask(scores, 2))


def test_contains_is_whole_word_after_normalization():
    assert contains("The Eiffel Tower, Paris.", "eiffel tower")
    assert not contains("Parisian", "paris")
    assert not contains("anything", "")
    assert is_short_answer("12") and is_short_answer("Two") and not is_short_answer("Paris")
    assert not is_short_answer("New York")


def test_kappa_matches_definition():
    a = np.array([True, True, False, False])
    b = np.array([True, False, False, False])
    assert kappa(a, b) == 0.5


def test_paired_cis_equal_one_bootstrap_per_vector():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=50), rng.normal(size=50)
    out = paired_cis({"x": x, "y": y}, n_boot=400, chunk=100)
    for name, v in (("x", x), ("y", y)):
        draws = np.random.default_rng(42)
        boots = np.concatenate([v[draws.integers(0, 50, size=(200, 50))].mean(axis=1) for _ in range(2)])
        assert out[name] == {
            "diff": round(float(v.mean()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        }


def test_stratum_sensitivity_unit_factor_is_the_plain_difference():
    rng = np.random.default_rng(1)
    n = 120
    y0, y1 = rng.random(n), rng.random(n)
    use_r, use_c = rng.random(n) > 0.5, rng.random(n) > 0.5
    out = stratum_sensitivity(rng.integers(0, 6, n), rng.random(n) > 0.5, y0, y1, use_r, use_c, n_boot=100, chunk=50)
    assert sum(out["n_strata"]) == n
    unit = out["results"]["all_five_fail_alias_present"][2]
    plain = np.where(use_r, y1, y0) - np.where(use_c, y1, y0)
    assert abs(unit["router_minus_fc"] - plain.mean()) < 1e-12
    assert unit["router_minus_fc_ci95"][0] <= unit["router_minus_fc"] <= unit["router_minus_fc_ci95"][1]


def test_failure_map_counts_and_shares():
    agreement = np.array([1.0, 1.0, 1 / 3, 2 / 3])
    confidence = np.array([0.9, 0.1, 0.8, 0.6])
    use = np.array([False, True, False, True])
    llm, rag = np.array([0.0, 1.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0, 1.0])
    stats = failure_map_stats(agreement, confidence, use, llm, rag, ["a", "a", "b", "b"])
    assert stats["missed"] == 1 and stats["harmful"] == 1
    assert stats["unanimous_high_share"] == 25.0 and stats["unanimous_high_miss"] == 100.0
    assert stats["grid_count"][2] == [1, 0, 0, 1]
    assert stats["harmful_rate_by_agreement_pct"]["3/3"] == 50.0


def test_sample_error_cases_caps_each_cell():
    cases = pd.DataFrame(
        {
            "qid": [f"q{i:02d}" for i in range(40)],
            "dataset": ["a", "b"] * 20,
            "error_router": ["harmful", "missed", "", "missed"] * 10,
        }
    )
    sample = sample_error_cases(cases, per_cell=3)
    assert sample.groupby(["error_router", "dataset"]).size().max() <= 3
    assert set(sample.error_router) <= {"harmful", "missed"}
    assert sample.qid.tolist() == sample_error_cases(cases, per_cell=3).qid.tolist()


def test_sufficiency_agreement_counts():
    cases = pd.DataFrame(
        {
            "qid": ["a", "b", "c", "d"],
            "error_router": ["harmful", "missed", "missed", ""],
            "ctx_has_gold": [True, False, True, True],
        }
    )
    labels = {
        "a": ("harmful_invocation", "sufficient"),
        "b": ("missed_benefit", "insufficient"),
        "c": ("missed_benefit", "partial"),
    }
    out = sufficiency_agreement(cases, labels)
    assert out["n_errors"] == 3 and out["agreement_gold_vs_sufficient"] == round(2 / 3, 4)
    assert out["missed"]["table"]["alias present"]["partial"] == 1


def test_demo_cases_prefer_the_listed_question():
    frame = pd.DataFrame(
        {
            "qid": ["x1", "x2"],
            "dataset": ["hotpot_qa", "hotpot_qa"],
            "question": ["q1", "q2"],
            "gold_answers": [json.dumps(["Agra"]), json.dumps(["Rome"])],
            "llm_answers": [str(["Agra"] * 5), str(["Rome"] * 5)],
            "rag_answer": ["Delhi", "Milan"],
            "y0": [1.0, 1.0],
            "y1": [0.0, 0.0],
            "agreement": [1.0, 1.0],
            "conf": [1.0, 0.9],
            "score": [0.2, 0.3],
        }
    )
    cases = select_demo_cases(frame, 0.5, {"correct_skip": ("x2", "hotpot_qa"), "harmful_invocation": ("x1", "squad")})
    assert cases["correct_skip"]["qid"] == "x2" and cases["correct_skip"]["rule"] == "preferred qid kept"
    assert "qid" not in cases["harmful_invocation"]


def test_judge_prompt_lists_the_categories():
    assert JUDGE_PROMPT.startswith("You are auditing paired cached answers")
    assert "- answer_form_or_metric_artifact: " in JUDGE_PROMPT
    assert JUDGE_PROMPT.endswith("Do not output Markdown or chain-of-thought.\n")
