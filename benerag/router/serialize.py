"""Serialization of the observation O(q) of Eq. (4) into router input text (Appendix C.1; Table 11; Appendix D.1).

The full observation text (input F) lists the fields in the order of Appendix C.1, which names them [QUESTION],
[SAMPLE k] and [SELF-ASSESSMENT]; the literal field labels the routers are trained on are:

    Question: <question>
    Sample 1: <first sampled answer>
    ...
    Sample K: <K-th sampled answer>
    Self-reported confidence: <verbalized confidence>

with the confidence written as Python's ``str`` of the parsed float (``None`` when it is missing). Retrieved context,
RAG output, references and branch scores are never part of it. Reduced inputs (question-only Q of Appendix D.1, the
input ablation of Table 11) keep only the lines that start with the field prefixes of the variant: the question-only
input keeps the ``Question:`` line. Line filtering drops continuation lines of fields that contain line breaks, which
is the text the reduced-input routers are trained on. The encoder truncates every text to 256 tokens.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

QUESTION_PREFIX = "Question:"
QUESTION_PREFIX_PATTERN = "^Question: "
SAMPLE_PREFIX = "Sample "
MAX_TOKENS = 256

# Field prefixes kept by each input variant (None keeps the full text). Table 11 rows: question = "Question only"
# (also the Q input of Q-B / Q-C), samples = "Sampled answers only", qs = "Question + samples", full = all fields.
TEXT_VARIANTS: dict[str, tuple[str, ...] | None] = {
    "full": None,
    "question": (QUESTION_PREFIX,),
    "samples": (SAMPLE_PREFIX,),
    "qs": (QUESTION_PREFIX, SAMPLE_PREFIX),
}


def serialize_observation(question: object, samples: Sequence[object], confidence: float | None) -> str:
    """Full observation text of O(q) = (q, A^(0)(q), c_conf(q)) (Eq. (4)): the question, the first K sampled answers
    and the verbalized confidence."""
    lines = [f"Question: {question!s}"]
    lines += [f"Sample {i}: {sample!s}" for i, sample in enumerate(samples, 1)]
    lines.append(f"Self-reported confidence: {confidence!s}")
    return "\n".join(lines)


def restrict_text(text: str, variant: str) -> str:
    """Keep the lines of the fields in ``variant`` (in text order within a field, grouped by field)."""
    prefixes = TEXT_VARIANTS[variant]
    if prefixes is None:
        return text
    lines = str(text).split("\n")
    kept = []
    for prefix in prefixes:
        fields = [line for line in lines if line.startswith(prefix)]
        if not fields:
            raise ValueError(f"Input variant {variant!r} requires a {prefix!r} field")
        kept.extend(fields)
    return "\n".join(kept)


def restrict_texts(texts: Iterable[str], variant: str) -> list[str]:
    """``restrict_text`` over many texts."""
    return [restrict_text(text, variant) for text in texts]


def question_from_text(text: pd.Series) -> pd.Series:
    """Question of a serialized observation: its first line without the leading 'Question: ' prefix."""
    return text.str.split("\n").str[0].str.replace(QUESTION_PREFIX_PATTERN, "", regex=True)
