import numpy as np

from benerag.baselines import info_need, rowen, selfrag


def test_rowen_parser_strips_numbering_and_preamble():
    text = "Here are six semantically equivalent questions?\n1. Who wrote X?\n- Who is the author of X?\n(3) Which person wrote X?"
    lines = rowen.parse_numbered_lines(text, 6, "FB")
    assert lines == ["Who wrote X?", "Who is the author of X?", "Which person wrote X?", "FB", "FB", "FB"]


def test_rowen_parser_keeps_chinese_questions_and_truncates():
    text = "\n".join(f"{i}. 问题{i}？" for i in range(1, 9))
    assert rowen.parse_numbered_lines(text, 6, "FB") == [f"问题{i}？" for i in range(1, 7)]


def test_rowen_fallback_uses_question():
    lines, n = rowen.parse_with_fallback("1. A?\nno question here", "orig?")
    assert lines == ["A?"] + ["orig?"] * 5 and n == 5


def test_rowen_verdicts():
    assert rowen.verdict_values(["True.", "false", "TRUE", "It is true"]) == [1.0, 0.0, 1.0, 1.0]


def test_rowen_messages():
    assert rowen.paraphrase_messages("Q?") == [{"role": "user", "content": (
        "For the question [Q?], provide 6 semantically equivalent questions.")}]
    assert rowen.translate_messages(["a?", "b?"])[0]["content"].endswith("\n1. a?\n2. b?")
    assert rowen.english_answer_messages("Q?")[1]["content"] == "Question: Q?\nAnswer:"


def test_probability_parser():
    cases = {"0.3": 0.3, "30%": 0.3, "Probability: .25": 0.25, "1.5": None, "none": None, "0.9.": 0.9, "100 %": None}
    for raw, want in cases.items():
        assert info_need.parse_probability(raw) == want, raw
    np.testing.assert_array_equal(info_need.probability_scores(["0.1", "x"]), [0.1, 0.5])


def test_yes_no_parser_and_decisions():
    assert [info_need.parse_yes_no(x) for x in ("Yes.", " no", "Nope", "maybe")] == [1, 0, 0, None]
    assert info_need.yes_no_retrieve(["Yes", "No.", "unclear"]).tolist() == [True, False, True]


def test_selfrag_prompts():
    assert selfrag.prompt("aligned", "Q?") == ("### Instruction:\nAnswer with the shortest span that answers the "
                                               "question. Do not explain.\nQuestion: Q?\nAnswer:\n\n### Response:\n")
    with_doc = selfrag.prompt_with_passage("short_answer", "Q?", "p" * 2000)
    assert with_doc.endswith("[Retrieval]<paragraph>" + "p" * 1200 + "</paragraph>")
    assert "Short answer:" in selfrag.prompt("short_answer", "Q?")


def test_selfrag_cleanup_and_context():
    raw = "[Retrieval]<paragraph>x\ny</paragraph> Paris [Fully supported][Utility:5]"
    assert selfrag.clean_generation(raw) == "Paris"
    assert selfrag.split_context("a\n\n\n\nb\n\n ") == ["a", "b"]


def test_selfrag_own_answer_outcomes():
    out = selfrag.own_answer_outcomes(["Paris", "the cat"], ["['Paris']", "['a dog', 'cat']"])
    np.testing.assert_allclose(out["llm_f1"], [1.0, 2 / 3])
    np.testing.assert_array_equal(out["llm_f1"], out["rag_f1"])
    assert set(out) == {"llm_f1", "rag_f1"}
