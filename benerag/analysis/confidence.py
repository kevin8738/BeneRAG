"""Confidence calibration, estimator calibration, label stability and the confidence-input ablation (Appendix F.1).

verbalized confidence  c_conf against correctness (token F1 >= 0.5) of the first sampled answer it rates: ten
                       equal-width bins (ECE), AUROC, mean confidence vs accuracy
estimator calibration  the router's sigmoid score b_theta against z_ben: ten-bin ECE and Brier score, against the
                       Brier score of the constant empirical benefit rate
label stability        on every record: the benefit label when the majority of samples 1-3 is replaced by the
                       majority of samples 3-5 or by sample 4 or 5 alone (agreement, Cohen's kappa), margins
                       0 / 0.10 vs 0.05, and the share of positive labels flagged by an answer-form proxy
confidence ablation    BeneRAG with the full input minus the run without the confidence line (the confidence
                       contribution to Table 11): benefit and harm AUROC differences with paired question-bootstrap
                       CIs (B = 10,000, seed 42)
"""

from __future__ import annotations

import json
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from benerag.labels import BENEFIT_EPS, harm_label
from benerag.metrics import auroc
from benerag.stats import BOOTSTRAP_REPLICATES, BootstrapCI, bootstrap_index_blocks, percentile_ci
from benerag.text import majority_answer, normalize_answer, parse_gold_answers, token_f1

CORRECT_F1 = 0.5
N_BINS = 10
ALTERNATIVES = ("maj_345", "single_4", "single_5")
MARGINS = (0.0, 0.10)


def confidence_bins(confidence: np.ndarray) -> np.ndarray:
    """Bin index 0..9 of [0, 0.1), ..., [0.9, 1.0]."""
    return np.minimum(np.searchsorted(np.arange(N_BINS + 1) / N_BINS, confidence, side="right") - 1, N_BINS - 1)


def reliability(confidence: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """Ten-bin ECE, AUROC, mean confidence and accuracy of a confidence against binary correctness."""
    bins = confidence_bins(confidence)
    ece = 0.0
    for j in range(N_BINS):
        m = bins == j
        if m.any():
            ece += int(m.sum()) * abs(float(confidence[m].mean()) - float(correct[m].mean()))
    return {
        "n": len(confidence),
        "ece": ece / len(confidence),
        "auroc": auroc(correct, confidence),
        "mean_confidence": float(confidence.mean()),
        "empirical_accuracy": float(correct.mean()),
    }


class ConfidenceReport(TypedDict):
    metrics: dict[str, float]
    parse_failures_test: int
    parse_failures_total: int
    records_total: int


def verbalized_confidence(test: pd.DataFrame, branches: pd.DataFrame, confidence_all: np.ndarray) -> ConfidenceReport:
    """Calibration of the verbalized confidence against sample-1 correctness on the test rows.

    ``test`` (frame order) holds ``self_confidence_score``; ``branches`` the ``llm_answers`` and ``gold_answers`` of
    the same rows; ``confidence_all`` the confidence of every record (parse failures are NaN).
    """
    confidence = test["self_confidence_score"].to_numpy(float)
    first = [json.loads(x)[0] for x in branches["llm_answers"]]
    correct = (
        np.array([token_f1(a, parse_gold_answers(g)) for a, g in zip(first, branches["gold_answers"], strict=True)])
        >= CORRECT_F1
    ).astype(float)
    return {
        "metrics": reliability(confidence, correct),
        "parse_failures_test": int(np.isnan(confidence).sum()),
        "parse_failures_total": int(np.isnan(confidence_all).sum()),
        "records_total": len(confidence_all),
    }


def score_calibration(scores: np.ndarray, benefit: np.ndarray, n_bins: int = N_BINS) -> dict[str, float]:
    """Ten equal-width-bin ECE and Brier score of a score against z_ben, and the Brier score of the constant
    empirical benefit rate."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(float(scores[m].mean()) - float(benefit[m].mean()))
    rate = float(benefit.mean())
    return {
        "ECE": float(ece),
        "Brier": float(np.mean((scores - benefit) ** 2)),
        "Brier_constant": rate * (1 - rate),
        "benefit_rate": rate,
    }


def contains(haystack: object, needle: object) -> bool:
    """Whole-word containment after canonical normalization; an empty needle never matches."""
    h, n = normalize_answer(str(haystack)), normalize_answer(str(needle))
    return bool(n) and f" {n} " in f" {h} "


def label_record(llm_answers: str, gold: object, rag_answer: str) -> dict[str, object]:
    """No-retrieval F1 of the canonical answer and of every alternative, and the answer-form containment flag."""
    samples = json.loads(llm_answers)
    aliases = parse_gold_answers(gold)
    canonical = majority_answer(samples[:3])
    rec = {
        "y0": float(token_f1(canonical, aliases)),
        "n_samples": len(samples),
        "maj_345": float(token_f1(majority_answer(samples[2:5]), aliases)) if len(samples) >= 5 else np.nan,
        "contain": bool(contains(canonical, rag_answer) or contains(rag_answer, canonical)),
    }
    for j in (4, 5):
        rec[f"single_{j}"] = float(token_f1(samples[j - 1], aliases)) if len(samples) >= j else np.nan
    return rec


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa of two binary label vectors."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


class LabelStability(TypedDict):
    n_records: int
    rows_with_5_samples: int
    _y0: NotRequired[np.ndarray]
    sampling_stability: dict[str, dict[str, float]]
    margin_changed_share: dict[float, float]
    answer_form_proxy_share: float
    llm_f1_max_abs_diff_vs_frame: NotRequired[float]


def label_stability(branches: pd.DataFrame, rag_f1: np.ndarray, margin: float = BENEFIT_EPS) -> LabelStability:
    """Agreement / kappa of the alternative labels, margin sensitivity and the answer-form proxy over all records."""
    records = pd.DataFrame(
        [
            label_record(*row)
            for row in branches[["llm_answers", "gold_answers", "rag_answer"]].itertuples(index=False, name=None)
        ]
    )
    y0 = records["y0"].to_numpy(float)
    y_orig = (rag_f1 - y0 > margin).astype(int)
    sampling = {}
    for name in ALTERNATIVES:
        alternative = (rag_f1 - records[name].to_numpy(float) > margin).astype(int)
        sampling[name] = {"agreement": float((y_orig == alternative).mean()), "kappa": kappa(y_orig, alternative)}
    margins = {mg: float(((rag_f1 - y0 > mg).astype(int) != y_orig).mean()) for mg in MARGINS}
    both = (y0 >= CORRECT_F1) & (rag_f1 >= CORRECT_F1)
    proxy = float((both | records["contain"].to_numpy(bool))[y_orig == 1].mean())
    return {
        "n_records": len(y0),
        "rows_with_5_samples": int((records["n_samples"] == 5).sum()),
        "_y0": y0,
        "sampling_stability": sampling,
        "margin_changed_share": margins,
        "answer_form_proxy_share": proxy,
    }


class AurocDifference(BootstrapCI):
    n_boot: int


def auroc_difference_ci(
    labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = BOOTSTRAP_REPLICATES
) -> AurocDifference:
    """AUROC(a) - AUROC(b) with a paired question-bootstrap CI (both AUROCs recomputed on every resample)."""
    labels = np.asarray(labels, int)
    point = auroc(labels, scores_a) - auroc(labels, scores_b)
    draws = []
    for idx in bootstrap_index_blocks(len(labels), n_boot):
        for row in idx:
            y = labels[row]
            if y.min() != y.max():
                draws.append(roc_auc_score(y, scores_a[row]) - roc_auc_score(y, scores_b[row]))
    return {"mean": point, "ci95": percentile_ci(draws), "n_boot": len(draws)}


def confidence_ablation(test: pd.DataFrame, full: np.ndarray, without: np.ndarray) -> dict[str, AurocDifference]:
    """Full input minus the input without confidence: benefit AUROC (against z_ben) and harm AUROC (negated scores
    against 1[Delta < -0.05]) differences with paired question-bootstrap CIs."""
    harm = harm_label(test["llm_f1"].to_numpy(float), test["rag_f1"].to_numpy(float))
    return {
        "benefit_AUROC": auroc_difference_ci(test["y_benefit"].to_numpy(int), full, without),
        "harm_AUROC": auroc_difference_ci(harm, -full, -without),
    }
