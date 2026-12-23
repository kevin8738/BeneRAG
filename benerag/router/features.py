"""Observation features of the router frame (training-free triggers, Appendix D.2; error analysis, Appendix I).

The routers read only the serialized text (Appendix C.1). Three columns of the K sampled answers A^(0)(q) and the
verbalized confidence c_conf(q) are kept in the frame: ``n_unique_answers`` (agreement trigger, Appendix D.2),
``self_confidence_score`` (confidence trigger, Appendix D.2; Figure 5, Table 22) and ``agreement_rate`` (share of
the majority answer; Figure 5, Table 22). Answers are compared after the canonical normalization of Appendix A.2.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import pandas as pd

from benerag.text import normalize_answer, parse_gold_answers


def _safe_answers(answers: object) -> list[str]:
    cleaned = [str(x or "").strip() for x in parse_gold_answers(answers)]
    return cleaned if cleaned else [""]


def answer_features(samples: Sequence[str], confidence: float | None = None) -> dict[str, float]:
    """Agreement rate and number of distinct normalized answers of the K sampled answers, and the verbalized
    confidence (0 when it was not parsed)."""
    normalized = [normalize_answer(a) for a in _safe_answers(list(samples))]
    counts = Counter(normalized)
    return {
        "agreement_rate": float(counts.most_common(1)[0][1] / max(len(normalized), 1)),
        "n_unique_answers": len(set(normalized)),
        "self_confidence_score": (float(confidence) if confidence is not None and not pd.isna(confidence)
                                  else 0.0),
    }
