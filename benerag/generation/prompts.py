"""Prompts of the three generation jobs of Appendix A.1, identical for every generator.

``llm``  no-retrieval answer: the question only.
``conf`` verbalized confidence about the first sampled no-retrieval answer (the instruction quoted in Appendix A.1).
         The user turn has no line break between the question and ``Answer:``; every confidence in the paper was
         elicited with this prompt.
``rag``  retrieval answer: the context block, then the question.
Local generators render the (system, user) pair with their chat template and ``add_generation_prompt=True``; API
generators receive the two turns as they are.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

ANSWER_FORMAT = "Answer with the shortest span that answers the question. Do not explain."
NO_RETRIEVAL_SYSTEM = ANSWER_FORMAT
NO_RETRIEVAL_USER = "Question: {question}\nAnswer:"
RAG_SYSTEM = "Use the context. " + ANSWER_FORMAT
RAG_USER = "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
CONFIDENCE_SYSTEM = "Output only a number between 0 and 1 indicating how likely the answer is correct."
CONFIDENCE_USER = "Question: {question}Answer: {answer}\nConfidence:"

PROMPT_TEMPLATES = {
    "llm": (NO_RETRIEVAL_SYSTEM, NO_RETRIEVAL_USER),
    "rag": (RAG_SYSTEM, RAG_USER),
    "conf": (CONFIDENCE_SYSTEM, CONFIDENCE_USER),
}

Messages = list[dict[str, str]]


def _llm_user(question: object, _extra: object) -> str:
    return NO_RETRIEVAL_USER.format(question=question)


def _conf_user(question: object, first_sample: object) -> str:
    if first_sample is None:
        raise ValueError("confidence requires a first sample for every question; check the llm outputs")
    return CONFIDENCE_USER.format(question=question, answer=first_sample)


def _rag_user(question: object, context: object) -> str:
    return RAG_USER.format(context=context, question=question)


_USER: dict[str, Callable[[object, object], str]] = {"llm": _llm_user, "conf": _conf_user, "rag": _rag_user}
_SYSTEM = {"llm": NO_RETRIEVAL_SYSTEM, "conf": CONFIDENCE_SYSTEM, "rag": RAG_SYSTEM}


def job_prompt(job: str, question: object, extra: object = None) -> tuple[str, str]:
    """(system, user) of a job; ``extra`` is the first sampled answer (conf) or the context (rag)."""
    return _SYSTEM[job], _USER[job](question, extra)


def chat_messages(system: str | None, user: str) -> Messages:
    """System and user turns in chat-message form (user turn only when ``system`` is None)."""
    turns = [] if system is None else [{"role": "system", "content": system}]
    return turns + [{"role": "user", "content": user}]


def job_messages(job: str, question: object, extra: object = None) -> Messages:
    """Chat messages of a job."""
    return chat_messages(*job_prompt(job, question, extra))


def render_messages(tokenizer, messages: Messages, chat_template_kwargs: Mapping[str, object] | None = None) -> str:
    """Prompt string of a local generator's chat template, ending with the generation prompt."""
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                         **dict(chat_template_kwargs or {}))


def render_chat_prompt(tokenizer, system: str, user: str,
                       chat_template_kwargs: Mapping[str, object] | None = None) -> str:
    """Rendered prompt of one (system, user) pair."""
    return render_messages(tokenizer, chat_messages(system, user), chat_template_kwargs)
