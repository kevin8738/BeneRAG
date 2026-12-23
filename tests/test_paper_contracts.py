"""Fixed examples for published sampling, formatting and file conventions."""

import numpy as np
import pytest

from benerag.analysis.errors import matched_count_mask
from benerag.analysis.reporting import markdown_table, write_result
from benerag.cost import accounting
from benerag.data.chunking import CONTEXT_CHARS
from benerag.paths import run_stem, score_file
from benerag.policy import exact_budget_masks
from benerag.protocols import report as protocol_report
from benerag.protocols import seeds as protocol_seeds
from benerag.router import REFERENCE_SEED, SEEDS
from benerag.transfer import report as transfer_report
from benerag.transfer import seeds as transfer_seeds
from benerag.transfer.budgets import served_at_budgets
from benerag.transfer.recalibration import matched_budget_f1
from benerag.transfer.targets import canonical_qids


def test_table_18_and_matched_count_keep_their_standalone_draw():
    # Ties at the cutoff expose the two documented RNG streams.
    scores = [0.9, 0.4, 0.4, 0.1]
    llm, rag = [0.0] * 4, [0.0, 1.0, 0.0, 0.0]
    assert matched_budget_f1(scores, llm, rag) == 0.25
    np.testing.assert_array_equal(matched_count_mask(scores, 2), [True, True, False, False])
    assert served_at_budgets(llm, rag, scores)[0.5].mean() == 0.0
    np.testing.assert_array_equal(exact_budget_masks(scores)[0.5], [True, False, True, False])


def test_paper_reference_settings_and_order(tmp_path):
    assert protocol_seeds.SEEDS == transfer_seeds.SEEDS == SEEDS == (42, 43, 44, 45, 46)
    assert REFERENCE_SEED == 42
    assert CONTEXT_CHARS == accounting.CONTEXT_CHARS == 700
    assert score_file(run_stem("benerag"), "test").name == "benerag_s42_test.csv"
    split = tmp_path / "split.csv"
    split.write_text("qid,split\n03,test\n02,val\n01,test\n")
    assert canonical_qids(split) == ["03", "01"]


def test_table_renderers_preserve_paper_conventions(tmp_path):
    header = ["Router", "RR"]
    assert markdown_table(header, [["A", None], ["B", 0.125]]) == [
        "| Router | RR |",
        "|---|---|",
        "| A | - |",
        "| B | 0.1250 |",
    ]
    assert protocol_report.table(header, [["A", protocol_report.num(None)]]) == [
        "| Router | RR |",
        "|---|---|",
        "| A |  |",
    ]
    lines = transfer_report.table(header, [["A", transfer_report.half_up(0.5485)]])
    assert lines == ["| Router | RR |", "| --- | ---: |", "| A | 0.549 |"]
    output = write_result(tmp_path, "run", {"RR": 0.5485}, "Results", lines)
    assert output.with_suffix(".md").read_text() == "# Results\n\n" + "\n".join(lines) + "\n"


def test_canonical_split_must_not_silently_move_duplicate_ids(tmp_path):
    split = tmp_path / "split.csv"
    split.write_text("qid,split\nq1,test\nq1,train\n")
    with pytest.raises(ValueError, match="duplicate"):
        canonical_qids(split)
