import json

import numpy as np

from benerag.data import natural_questions as nq
from benerag.data import transfer_sets as ts


def test_sample_order_is_the_seed_42_choice_call():
    expected = np.random.default_rng(42).choice(7993, 2000, replace=False)
    assert np.array_equal(ts.sample_order(7993, 2000), expected)
    full = ts.sample_order(10)
    assert sorted(full.tolist()) == list(range(10))


def test_triviaqa_record_uses_first_nonempty_page_and_unique_answers():
    row = {
        "question_id": "tc_1",
        "question": "Q?",
        "answer": {"value": "Paris", "aliases": ["Paris", "City of Light"]},
        "entity_pages": {"title": ["Empty", "France"], "wiki_context": ["  ", "France page"]},
        "search_results": {"title": ["S"], "wiki_context": ["search page"]},
    }
    rec = ts.triviaqa_record(row, 7)
    assert rec["qid"] == "triviaqa_tc_1" and rec["source_document"] == "France page"
    assert (rec["evidence_field"], rec["evidence_title"], rec["evidence_pages"]) == ("entity_pages", "France", 2)
    assert json.loads(rec["gold_answers"]) == ["Paris", "City of Light"]
    assert rec["source_index"] == 7 and list(rec) == ts.QUESTION_COLUMNS


def test_musique_document_renders_every_paragraph_in_idx_order():
    example = {
        "id": "2hop__1",
        "question": "Q?",
        "index": 3,
        "answers": ["A", "B"],
        "paragraphs": [("T0", "zero"), ("T1", "one")],
    }
    rec = ts.musique_record(example)
    assert rec["source_document"] == "T0: zero\n\nT1: one"
    assert rec["evidence_title"] == "T0 | T1" and rec["qid"] == "musique_2hop__1"


def test_nq_plain_text_glues_byte_adjacent_tokens_and_breaks_at_blocks():
    tokens = ["<p>", "Price", "78", "%", "</p>", "<p>", "next", "</p>"]
    html = [True, False, False, False, True, True, False, True]
    starts = [0, 3, 9, 11, 12, 16, 19, 23]
    ends = [3, 8, 11, 12, 16, 19, 23, 27]
    assert nq.plain_text(tokens, html, starts, ends, nq.BLOCK_TAGS) == "Price 78%\n\nnext"
    assert nq.plain_text(tokens, html) == "Price 78 % next"


def test_nq_eligibility_follows_the_nq_open_rule():
    html = np.array([False] * 10)
    short = [{"start_token": [0], "end_token": [3]}]
    long = [{"start_token": [0], "end_token": [8]}]
    assert nq.is_eligible(short, html)
    assert nq.is_eligible(long + short, html)
    assert not nq.is_eligible(long, html)
    assert not nq.is_eligible([], html) and not nq.is_eligible(None, html)
    html_inside = np.array([False, True, True, True, True, False, False, False, False, False])
    assert nq.is_eligible(long, html_inside)
