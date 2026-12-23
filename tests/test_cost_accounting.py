import math

import pandas as pd
import pytest

from benerag.cost import accounting
from benerag.cost.accounting import ComponentMeans, RowSpec
from benerag.generation.prompts import NO_RETRIEVAL_SYSTEM

C = ComponentMeans(
    llm_in=50.0, sample_out=(4.0, 5.0, 6.0, 7.0, 8.0), conf_in=60.0, conf_out=8.0, rag_in=200.0, rag_out=4.0
)


def test_generation_cost_and_display():
    assert accounting.generation_cost(200.0, 4.0) == 54.0
    assert accounting.display_tokens(109.56) == 110
    assert accounting.display_tokens(2.5) == 3
    assert accounting.display_tokens(2.4999) == 2
    assert accounting.display_tokens(float("nan")) is None


def test_row_rules():
    rates = {"Adaptive-RAG": 0.9, "BeneRAG (K=3)": 0.6}
    overheads = {"SeaKR": (150.0, 180.0)}
    rows = {
        spec.method: accounting.cost_row(C, spec, rates, overheads)
        for spec in (
            RowSpec("Always LLM", "always_llm"),
            RowSpec("Always RAG", "always_rag"),
            RowSpec("Adaptive-RAG", "question_router"),
            RowSpec("BeneRAG (K=3)", "benerag", k=3),
            RowSpec("SeaKR", "overhead", overhead="SeaKR"),
        )
    }
    assert (rows["Always LLM"]["input_tokens"], rows["Always LLM"]["output_tokens"]) == (50.0, 4.0)
    assert rows["Always RAG"]["rr"] == 1.0
    assert rows["Adaptive-RAG"]["input_tokens"] == pytest.approx(0.9 * 200 + 0.1 * 50)
    assert rows["Adaptive-RAG"]["output_tokens"] == pytest.approx(0.9 * 4 + 0.1 * 4)
    assert rows["BeneRAG (K=3)"]["input_tokens"] == pytest.approx(3 * 50 + 60 + 0.6 * 200)
    assert rows["BeneRAG (K=3)"]["output_tokens"] == pytest.approx(4 + 5 + 6 + 8 + 0.6 * 4)
    assert math.isnan(rows["SeaKR"]["rr"])  # no SeaKR rate given
    seakr = accounting.cost_row(C, RowSpec("SeaKR", "overhead", overhead="SeaKR"), {"SeaKR": 0.5}, overheads)
    assert seakr["input_tokens"] == pytest.approx(150 + 0.5 * 200 + 0.5 * 50)
    assert seakr["output_tokens"] == pytest.approx(180 + 0.5 * 4 + 0.5 * 4)
    assert seakr["gen_cost"] == pytest.approx(0.25 * seakr["input_tokens"] + seakr["output_tokens"])


def test_component_means_from_tokens():
    tokens = pd.DataFrame(
        {
            "llm_in": [1, 2],
            "conf_in": [3, 5],
            "rag_in": [10, 20],
            "rag_out": [1, 2],
            **{f"s{j}_out": [j, j + 1] for j in range(1, 6)},
        }
    )
    c = ComponentMeans.from_tokens(tokens)
    assert (c.llm_in, c.conf_in, c.rag_in, c.rag_out, c.conf_out) == (1.5, 4.0, 15.0, 1.5, 8.0)
    assert c.sample_out == (1.5, 2.5, 3.5, 4.5, 5.5)
    assert c.no_retrieval(3) == (4.5, 7.5)


def test_seakr_probe_tokens_excludes_stop_tokens():
    records = [
        {"prompt_tokens": 10, "gen_tokens": [64, 5, 7], "hit_max": [True, False, False]},
        {"prompt_tokens": 12, "gen_tokens": [3, 3, 3], "hit_max": [False, False, False]},
    ]
    probe = accounting.seakr_probe_tokens(records)
    assert probe.prompt_input == (30 + 36) / 2
    assert probe.generated_without_stop == ((64 + 4 + 6) + (2 + 2 + 2)) / 2


class _Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert kwargs == {"enable_thinking": False}
        return " ".join(m["content"] for m in messages) + " <gen>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": str(text).split()}


def test_question_tokens_counts_every_call():
    counter = accounting.TokenCounter(_Tokenizer())
    record = accounting.question_tokens(counter, "Who?", ["a b", "c"], "x y z", "ctx")
    assert record["s1_out"] == 2 and record["s2_out"] == 1 and record["s3_out"] == 0
    assert record["rag_out"] == 3
    assert record["llm_in"] == counter.messages(
        [{"role": "system", "content": NO_RETRIEVAL_SYSTEM}, {"role": "user", "content": "Question: Who?\nAnswer:"}]
    )


def test_token_rows_match_questions_in_input_order():
    counter = accounting.TokenCounter(_Tokenizer())
    rows = pd.DataFrame(
        {
            "samples": [["one"], ["two words"]],
            "rag_answer": ["two words", "one"],
            "qid": ["b", "a"],
            "question": ["Q1?", "Q2?"],
        }
    )
    result = accounting.per_question_tokens(counter, rows, {"a": "answer here"})
    assert result["qid"].tolist() == ["b", "a"]
    assert result["rag_out"].tolist() == [2, 1]
    assert result["s1_out"].tolist() == [1, 2]


def test_markdown_lists_unaccounted_methods():
    table = accounting.cost_table(C, {"BeneRAG (K=3)": 0.6}, {}, specs=(RowSpec("Always RAG", "always_rag"),))
    text = accounting.markdown_table(table)
    assert "| Always RAG | 200 | 4 | 54 | 1.0000 |" in text
    assert "| Self-RAG | - | - | - | - |" in text and "| Q-B | - | - | - | - |" in text
