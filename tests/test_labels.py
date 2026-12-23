import numpy as np
import pytest

from benerag.labels import (
    benefit_label,
    benefit_margin,
    correctness_label,
    harm_label,
    magnitude_weights,
    raw_magnitude_weights,
)

LLM = np.array([0.0, 0.5, 1.0, 0.2, 0.96])
RAG = np.array([1.0, 0.5, 0.0, 0.25, 1.0])


def test_margin_and_benefit_label():
    np.testing.assert_allclose(benefit_margin(LLM, RAG), [1.0, 0.0, -1.0, 0.05, 0.04])
    assert benefit_label(LLM, RAG).tolist() == [1, 0, 0, 0, 0]
    assert benefit_label(LLM, RAG, eps=0.0).tolist() == [1, 0, 0, 1, 1]


def test_correctness_and_harm_labels():
    assert correctness_label(LLM).tolist() == [1, 0, 0, 1, 0]
    assert harm_label(LLM, RAG).tolist() == [0, 0, 1, 0, 0]


def test_magnitude_weights_are_normalized_on_train_rows():
    train = np.array([True, True, True, False, False])
    raw = raw_magnitude_weights(LLM, RAG)
    np.testing.assert_allclose(raw, [1.0, 0.05, 1.0, 0.05, 0.05], atol=1e-12)
    w = magnitude_weights(LLM, RAG, train)
    assert w[train].mean() == pytest.approx(1.0)
    np.testing.assert_allclose(w, raw / (2.05 / 3))
