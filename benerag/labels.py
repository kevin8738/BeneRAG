"""Paired-outcome labels and loss weights (Section 3.1, Eqs. (2)-(3); Section 3.2, Eq. (5); Appendix D.1, Eq. (10)).

With y0 = y_0(q) the no-retrieval F1 and y1 = y_1(q) the retrieval F1 of the same question (Eq. (1)):
  benefit margin      Delta = y1 - y0                                      Eq. (2)
  benefit label       z_ben = 1[Delta > eps], eps = 0.05                   Eq. (3)
  correctness label   z_cor = 1[y0 < delta], delta = 0.5                   Eq. (10); positive = low-quality y0
  harm label          1[Delta < -0.05]                                     target of the harm AUROC (Appendix F.1)
  magnitude weight    v = max(|Delta|, gamma), gamma = 0.05; w = v / mean of v over the training rows (Section 3.2)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

BENEFIT_EPS = 0.05
WEIGHT_FLOOR = 0.05
CORRECTNESS_THRESHOLD = 0.5
HARM_MARGIN = 0.05


def benefit_margin(llm_f1: ArrayLike, rag_f1: ArrayLike) -> np.ndarray:
    """Context benefit Delta_S = y1 - y0 per question (Eq. (2))."""
    return np.asarray(rag_f1, dtype=float) - np.asarray(llm_f1, dtype=float)


def benefit_label(llm_f1: ArrayLike, rag_f1: ArrayLike, eps: float = BENEFIT_EPS) -> np.ndarray:
    """Binary benefit target z_ben = 1[Delta_S > eps] (Eq. (3)) as int64; Table 14 varies eps."""
    return (benefit_margin(llm_f1, rag_f1) > eps).astype(int)


def correctness_label(llm_f1: ArrayLike, threshold: float = CORRECTNESS_THRESHOLD) -> np.ndarray:
    """Correctness target z_cor = 1[y0 < delta] (Eq. (10)) as int64; positive = low-quality no-retrieval answer."""
    return (np.asarray(llm_f1, dtype=float) < threshold).astype(int)


def harm_label(llm_f1: ArrayLike, rag_f1: ArrayLike, margin: float = HARM_MARGIN) -> np.ndarray:
    """1[Delta_S < -margin] as int64 (retrieval lowers F1 by more than the margin; harm AUROC of Appendix F.1)."""
    return (benefit_margin(llm_f1, rag_f1) < -margin).astype(int)


def raw_magnitude_weights(llm_f1: ArrayLike, rag_f1: ArrayLike, floor: float = WEIGHT_FLOOR) -> np.ndarray:
    """v_i = max(|Delta_i|, gamma) per question, gamma the weight floor (Section 3.2)."""
    return np.maximum(np.abs(benefit_margin(llm_f1, rag_f1)), floor)


def magnitude_weights(llm_f1: ArrayLike, rag_f1: ArrayLike, train_mask: ArrayLike,
                      floor: float = WEIGHT_FLOOR) -> np.ndarray:
    """Weights w_i = v_i / mean_train(v) of the weighted BCE (Section 3.2) for every row."""
    raw = raw_magnitude_weights(llm_f1, rag_f1, floor)
    return raw / raw[np.asarray(train_mask, dtype=bool)].mean()
