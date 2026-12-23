from benerag.generation.prompts import (
    CONFIDENCE_SYSTEM,
    NO_RETRIEVAL_SYSTEM,
    RAG_SYSTEM,
    chat_messages,
    job_prompt,
    render_chat_prompt,
)


def test_job_prompts_are_the_reported_strings():
    assert job_prompt("llm", "Who?") == (
        "Answer with the shortest span that answers the question. Do not explain.",
        "Question: Who?\nAnswer:",
    )
    assert job_prompt("rag", "Who?", "CTX") == (
        "Use the context. Answer with the shortest span that answers the question. Do not explain.",
        "Context:\nCTX\n\nQuestion: Who?\nAnswer:",
    )
    assert job_prompt("conf", "Who?", "Ann") == (
        "Output only a number between 0 and 1 indicating how likely the answer is correct.",
        "Question: Who?Answer: Ann\nConfidence:",
    )
    assert RAG_SYSTEM == "Use the context. " + NO_RETRIEVAL_SYSTEM
    assert CONFIDENCE_SYSTEM.startswith("Output only a number")


class FakeTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        assert add_generation_prompt and not tokenize
        return repr((messages, kwargs))


def test_render_passes_chat_template_kwargs():
    rendered = render_chat_prompt(FakeTokenizer(), "S", "U", {"enable_thinking": False})
    assert rendered == repr((chat_messages("S", "U"), {"enable_thinking": False}))
    assert render_chat_prompt(FakeTokenizer(), "S", "U") == repr((chat_messages("S", "U"), {}))
