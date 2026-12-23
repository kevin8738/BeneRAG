"""Answer scoring and aggregation: normalization, token F1 and EM (Eq. (1); Appendix A.2, Eq. (8)), majority vote a_0.

The canonical normalization (Appendix A.2) lower-cases, strips, removes ASCII punctuation and collapses whitespace;
it does not remove articles. ``normalize_answer_squad`` is the official SQuAD variant (articles removed) used only for
the normalization sensitivity of Appendix E.3 (Table 10). The no-retrieval candidate a_0(q) is the normalized
majority vote over the sampled answers, ties going to the earliest sample (Section 3.1, Appendix A.1).
"""

from __future__ import annotations

import ast
import re
import string
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

_PUNCTUATION = set(string.punctuation)
_WHITESPACE = re.compile(r"\s+")
_ARTICLES = re.compile(r"\b(a|an|the)\b")

Normalizer = Callable[[object], str]


def normalize_answer(text: object) -> str:
    """Canonical normalization of Appendix A.2: lower case, outer strip, drop punctuation, collapse whitespace (no
    final strip, articles kept)."""
    if text is None:
        return ""
    lowered = str(text).lower().strip()
    kept = "".join(ch for ch in lowered if ch not in _PUNCTUATION)
    return _WHITESPACE.sub(" ", kept)


def normalize_answer_squad(text: object) -> str:
    """Official SQuAD normalization (Appendix E.3): lower case, remove articles and punctuation, collapse and strip
    whitespace."""
    if text is None:
        return ""
    lowered = _ARTICLES.sub(" ", str(text).lower())
    kept = "".join(ch for ch in lowered if ch not in _PUNCTUATION)
    return _WHITESPACE.sub(" ", kept).strip()


def parse_gold_answers(value: object) -> list:
    """Reference aliases from a list, an array or the string repr of a Python list; empty input gives ``[]``."""
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except Exception:
            return [value]
        return parsed if isinstance(parsed, list) else [parsed]
    if pd.isna(value):
        return []
    return [value]


# The same reader for any stored list cell, e.g. the JSON list of sampled answers in ``llm_answers``.
parse_list = parse_gold_answers


def token_f1_single(prediction: object, reference: object, normalize: Normalizer = normalize_answer) -> float:
    """Token-level F1 between one prediction and one reference (both empty gives 1, one empty gives 0)."""
    pred_tokens = normalize(prediction).split()
    ref_tokens = normalize(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    num_same = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: object, references: object, normalize: Normalizer = normalize_answer) -> float:
    """Branch score Score_S of Eq. (1), Eq. (8): token F1 against the best-matching reference alias; no reference
    gives 0."""
    if not isinstance(references, list):
        references = [references]
    if not references:
        return 0.0
    return max(token_f1_single(prediction, ref, normalize) for ref in references)


def exact_match(prediction: object, references: Sequence[object], normalize: Normalizer = normalize_answer) -> int:
    """Exact Match (Appendix A.2): 1 when the normalized prediction equals some normalized reference alias, else 0."""
    pred = normalize(prediction)
    return int(pred in {normalize(ref) for ref in references})


def majority_answer(samples: Sequence[str], normalize: Normalizer = normalize_answer) -> str:
    """Candidate a_0(q) (Section 3.1, Appendix A.1): normalized majority vote over sampled answers; ties go to the
    answer whose normalized form occurs first.

    The returned string is the first raw sample whose normalized form is the most common one.
    """
    normalized = [normalize(sample) for sample in samples]
    mode, _ = Counter(normalized).most_common(1)[0]
    for sample, norm in zip(samples, normalized, strict=True):
        if norm == mode:
            return sample
    return samples[0]
