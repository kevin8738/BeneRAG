"""Direct information-need prompting from the question alone (Appendix D.4; information-need rows of Table D.1).

The source generator is asked, without any retrieved text, whether it needs information it does not have
(direct prompting in the style of SKR). Probability router: greedy decoding, 8 new tokens; the first number of the
output is the score (a directly following '%' divides by 100; outputs without a number or outside [0, 1] fail and
score 0.5); retrieve iff score > tau, with tau the first maximizer of validation U_call (Eq. (7)) over 0.02, ..., 0.94
(grid rounded to two decimals, because the scores are short decimals). Yes/No router: greedy, 4 new tokens; skip
only when the output starts with 'no' (unparsed outputs retrieve).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from benerag.baselines import generator as qwen
from benerag.policy import UCALL_GRID

PROMPTS = {
    "probability": {
        "system": ("Output only a number between 0 and 1 indicating how likely it is that you need additional "
                   "information that you do not have in order to answer the question correctly."),
        "user": "Question: {question}\nProbability that you need additional information:",
    },
    "yes_no": {
        "system": "Answer with Yes or No only.",
        "user": "Question: {question}\nDo you need additional information to answer this question?",
    },
}
MAX_NEW_TOKENS = {"probability": 8, "yes_no": 4}
BATCH_SIZE = 64
PROBABILITY_FALLBACK = 0.5
TAU_GRID = np.round(UCALL_GRID, 2)
_NUMBER = re.compile(r"\d*\.?\d+")


def parse_probability(raw: object) -> float | None:
    """Appendix D.4 parse: first number of the output (percentages divided by 100) when it lies in [0, 1], else None."""
    text = str(raw)
    match = _NUMBER.search(text)
    if not match:
        return None
    value = float(match.group())
    if text[match.end():match.end() + 1] == "%":
        value /= 100.0
    return value if 0.0 <= value <= 1.0 else None


def parse_yes_no(raw: object) -> int | None:
    """1 for an output starting with 'yes', 0 for 'no', None otherwise (case-insensitive, stripped)."""
    text = str(raw).strip().lower()
    if text.startswith("yes"):
        return 1
    if text.startswith("no"):
        return 0
    return None


def probability_scores(raw_outputs: Sequence[object]) -> np.ndarray:
    """Probability-router scores with parse failures at the 0.5 fallback of Appendix D.4."""
    parsed = (parse_probability(raw) for raw in raw_outputs)
    return np.array([PROBABILITY_FALLBACK if value is None else value for value in parsed], dtype=float)


def yes_no_retrieve(raw_outputs: Sequence[object]) -> np.ndarray:
    """Yes/No-router decisions (retrieve on Yes, Appendix D.4): retrieve unless the output parses as 'no'."""
    return np.array([parse_yes_no(raw) != 0 for raw in raw_outputs], dtype=bool)


def tau_candidates(_: np.ndarray) -> np.ndarray:
    """Threshold grid of Appendix D.4: 0.02, 0.03, ..., 0.94 rounded to two decimals."""
    return TAU_GRID


class InfoNeedGenerator:
    """Greedy information-need prompting on the source generator."""

    def __init__(self, device: str, dtype: str = "float16", local_files_only: bool = False):
        self.tokenizer = qwen.load_tokenizer(local_files_only)
        self.model = qwen.load_model(device, dtype, local_files_only)
        eos_ids = qwen.eos_token_ids(self.tokenizer)
        self.kwargs = {kind: qwen.greedy_kwargs(self.tokenizer, eos_ids, n) for kind, n in MAX_NEW_TOKENS.items()}

    def run(self, kind: str, questions: Sequence[str]) -> list[str]:
        """Stripped outputs of one prompt kind ('probability' or 'yes_no') for a batch of questions."""
        prompt = PROMPTS[kind]
        prompts = [qwen.render_chat(self.tokenizer, qwen.chat_messages(prompt["system"],
                                                                       prompt["user"].format(question=q)))
                   for q in questions]
        return [text.strip() for text in qwen.generate_texts(self.tokenizer, self.model, prompts, self.kwargs[kind])]

    def settings(self) -> dict[str, Any]:
        """Decoding settings per prompt kind."""
        return dict(self.kwargs)
