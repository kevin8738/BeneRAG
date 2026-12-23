import pytest

from benerag.data.chunking import (
    CONTEXT_CHARS,
    document_chunks,
    document_parts,
    join_context,
    own_document_context,
    rank_by_score,
    split_text_windows,
)


def test_short_paragraph_with_few_sentences_is_split_into_sentences():
    assert split_text_windows("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_single_sentence_paragraph_is_one_chunk():
    assert split_text_windows("  just one sentence without a stop  ") == ["just one sentence without a stop"]


def test_long_paragraph_uses_420_char_windows_with_280_stride():
    text = "x" * 1000
    windows = split_text_windows(text)
    assert [len(w) for w in windows] == [420, 420, 420, 160]
    assert windows[1] == text[280:700]


def test_window_count_is_capped_at_16():
    assert len(split_text_windows("y" * 20000)) == 16


def test_document_parts_split_at_blank_lines():
    assert document_parts("a\n\nb\nc") == ["a", "b\nc"]
    assert document_parts(" a\nb ") == ["a\nb"]
    assert document_parts("   ") == []
    assert document_chunks("A. B.\n\nC") == ["A.", "B.", "C"]


def test_rank_ties_keep_pool_order_and_context_is_truncated():
    assert rank_by_score([1.0, 3.0, 3.0, 2.0]) == [1, 2, 3, 0]
    chunks = ["a" * 400, "b" * 400, "c" * 400]
    context = join_context(chunks, [2, 0, 1])
    assert len(context) == CONTEXT_CHARS
    assert context.startswith("c" * 400 + "\n\n" + "a")


def test_own_document_context_uses_bm25_top_chunks():
    pytest.importorskip("rank_bm25")
    doc = "Paris is the capital of France.\n\nBerlin is in Germany.\n\nRome is old."
    assert own_document_context(doc, "capital of France", top_k=1) == "Paris is the capital of France."
