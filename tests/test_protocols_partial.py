import numpy as np
import pandas as pd

from benerag.protocols.partial_evidence import attribute_both, title_colon_containment, worst_case_gap_bounds


def test_worst_case_gap_bounds_by_hand():
    use = np.array([True, False, False, True])
    llm = np.array([0.2, 0.6, 0.4, 0.0])
    rag = np.array([1.0, 0.5, 0.0, 0.3])
    changed = np.array([False, True, False, True])
    out = worst_case_gap_bounds(use, llm, rag, changed)
    # unchanged skipped question 2 contributes 0.4 - 0.0; changed skipped question 1 contributes 0.6 - x
    assert np.isclose(out["gap_interval"][0], (0.4 + 0.6 - 1.0) / 4)
    assert np.isclose(out["gap_interval"][1], (0.4 + 0.6) / 4)
    assert out["n"] == 4 and out["n_changed"] == 2


def test_title_colon_containment():
    contexts = {"a": "T1: x\n\nT2: y", "b": "T1: x", "c": "nothing", "d": "T1 without colon"}
    titles = {"a": ["T1", "T2"], "b": ["T1", "T2"], "c": ["T1", "T2"], "d": ["T1", "T2"]}
    out = title_colon_containment(contexts, titles)
    assert out["both_qids"] == ["a"] and out["none_n"] == 2
    assert out["both_pct"] == 25.0 and out["none_pct"] == 50.0


def test_attribution_labels_first_match_is_primary():
    replay = pd.DataFrame({"qid": ["a", "b", "c", "d"], "dropped": [1, 1, 1, 0],
                           "removed_own_visible": [1, 0, 0, 0], "removed_other_visible": [1, 0, 0, 0],
                           "same_title_other_visible": [0, 1, 0, 0]})
    out = attribute_both(replay, ["a", "b", "c", "d"])
    assert out["n_both"] == 4
    assert out["primary_counts"] == {"own_doc_reentry": 1, "other_doc_sametitle": 1, "string_only": 1,
                                     "not_removed": 1}
