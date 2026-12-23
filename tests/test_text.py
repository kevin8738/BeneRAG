from benerag.text import (
    exact_match,
    majority_answer,
    normalize_answer,
    normalize_answer_squad,
    parse_gold_answers,
    token_f1,
    token_f1_single,
)


def test_normalize_keeps_articles_and_trailing_space():
    assert normalize_answer("  The Eiffel-Tower! ") == "the eiffeltower"
    assert normalize_answer("Paris .") == "paris "
    assert normalize_answer(None) == ""


def test_squad_normalization_removes_articles():
    assert normalize_answer_squad("The  Eiffel Tower, a tower.") == "eiffel tower tower"


def test_token_f1_uses_best_alias():
    assert token_f1("Bernadette Soubirous", ["Saint Bernadette Soubirous"]) == 2 * (1.0 * (2 / 3)) / (1 + 2 / 3)
    assert token_f1("Lourdes", ["Paris", "lourdes"]) == 1.0
    assert token_f1("x", []) == 0.0
    assert token_f1_single("", "") == 1.0
    assert token_f1_single("a", "") == 0.0


def test_exact_match():
    assert exact_match("The answer.", ["the answer"]) == 1
    assert exact_match("answer", ["the answer"]) == 0


def test_parse_gold_answers():
    assert parse_gold_answers("['a', 'b']") == ["a", "b"]
    assert parse_gold_answers("plain text") == ["plain text"]
    assert parse_gold_answers("") == []
    assert parse_gold_answers(["x"]) == ["x"]


def test_majority_vote_first_occurrence_breaks_ties():
    assert majority_answer(["Paris.", "London", "paris"]) == "Paris."
    assert majority_answer(["London", "Paris", "Rome"]) == "London"
    assert majority_answer(["a", "B", "b"]) == "B"
