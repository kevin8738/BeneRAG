"""Repeated no-retrieval observations of the same questions (Appendix F.2: Tables 12 and F.1).

Each question has R = 5 independently generated observations (three sampled answers and a confidence each) and one
fixed retrieval answer; the frozen routers score every observation. The original 1,000 questions give Table 12; the
3,500-question set (original plus 2,500 extension questions) gives Table F.1 and the decision exchange after it, the
2,500 extension questions alone the extension estimate of the text.

  decision exchange      BeneRAG's decisions are exchanged uniformly within each question; the closed form
                         p_q * rag + (1 - p_q) * llm is checked against 2,000 random within-question permutations
  within-question AUROC  positive- vs negative-benefit observations of the same question, pooled over all such pairs
                         of the label-varying questions, with question-cluster bootstrap CIs (B = 10,000, seed 42)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from benerag.labels import BENEFIT_EPS
from benerag.router.serialize import serialize_observation
from benerag.stats import bootstrap_index_blocks, per_draw_bootstrap_counts, per_draw_bootstrap_means
from benerag.text import normalize_answer

REPEATS = 5
TABLE12_BOOT = 2000  # question-grouped bootstrap resamples of Table 12
PERMUTATIONS = 2000  # random within-question permutations that check the closed-form exchange
CLUSTER_BOOT = 10_000  # question-cluster bootstrap resamples of Table F.1
EXCHANGE_CHUNK = 500
SEED = 42
AUROC_ROWS = ("BeneRAG", "F-C")  # Table F.1 rows
# Table F.1 contrast and the contrasts with the unweighted F-B controls in the text after it.
CONTRASTS = (("BeneRAG", "F-C"), ("BeneRAG", "F-B"), ("BeneRAG", "F-B same device"))


def observation_rows(records: Sequence[Mapping], questions: Mapping[str, str], blocks: Sequence[int]) -> pd.DataFrame:
    """One row per (question, repetition) of the completed generation blocks, with the router input texts."""
    rows = pd.DataFrame(list(records))
    rows = rows[rows["block"].isin(blocks)].copy()
    if not (rows.groupby("qid").size() == REPEATS).all():
        raise ValueError(f"every question needs exactly {REPEATS} repetitions")
    rows["source"] = np.where(rows["block"] < 0, "original", "extension")
    rows["question"] = rows["qid"].map(questions)
    rows["text"] = [
        serialize_observation(q, s, c) for q, s, c in zip(rows["question"], rows["samples"], rows["conf"], strict=True)
    ]
    rows["q_text"] = [f"Question: {q}" for q in rows["question"]]
    rows["norm_final"] = rows["final"].map(normalize_answer)
    rows["samples_json"] = [json.dumps(s, ensure_ascii=False) for s in rows["samples"]]
    return rows.drop(columns=["samples"]).sort_values(["source", "qid", "rep"]).reset_index(drop=True)


class RepeatMatrices:
    """(questions x repetitions) views of a subset of the score table, questions in sorted order."""

    def __init__(self, rows: pd.DataFrame, score_columns: Mapping[str, str]):
        self.qids = sorted(rows["qid"].unique())
        q = len(self.qids)
        table = rows.set_index(["qid", "rep"]).sort_index()
        self.llm = table["llm_f1"].to_numpy(float).reshape(q, REPEATS)
        self.rag = table["rag_f1"].to_numpy(float).reshape(q, REPEATS)[:, 0]
        self.answers = table["norm_final"].to_numpy(object).reshape(q, REPEATS)
        self.scores = {name: table[col].to_numpy(float).reshape(q, REPEATS) for name, col in score_columns.items()}
        self.benefit = self.rag[:, None] - self.llm > BENEFIT_EPS

    @property
    def n(self) -> int:
        return len(self.qids)

    def served(self, use: np.ndarray) -> np.ndarray:
        return np.where(use, self.rag[:, None], self.llm)

    def exchanged(self, use: np.ndarray) -> np.ndarray:
        p = use.mean(axis=1, keepdims=True)
        return p * self.rag[:, None] + (1 - p) * self.llm


def share_changed(rows: Sequence) -> float:
    """Share of questions whose repetitions are not all equal."""
    return float(np.mean([len(set(row)) > 1 for row in rows]))


def per_draw_ci(values: np.ndarray, draws: int, rng: np.random.Generator, digits: int = 4) -> list[float]:
    """Percentile CI of the mean with one resample per draw from the given generator."""
    means = per_draw_bootstrap_means(values, draws, rng)
    return [round(float(np.percentile(means, p)), digits) for p in (2.5, 97.5)]


def permutation_check(mat: RepeatMatrices, use: np.ndarray) -> float:
    """Largest gap between the closed-form exchanged F1 and its mean over random within-question permutations."""
    rng = np.random.default_rng(SEED)
    q = mat.n
    empirical = np.zeros_like(mat.served(use))
    for _ in range(PERMUTATIONS):
        perm = np.argsort(rng.random((q, REPEATS)), axis=1)
        empirical += mat.served(np.take_along_axis(use, perm, axis=1))
    empirical /= PERMUTATIONS
    return float(np.abs(empirical - mat.exchanged(use)).max())


def question_only_matched(mat: RepeatMatrices, normal: np.ndarray, rr: float) -> dict:
    """Q-B thresholded at the quantile that matches the router's RR, and original BeneRAG minus Q-B with its CI."""
    qb = mat.scores["Q-B"][:, 0]
    use = np.repeat((qb > np.quantile(qb, 1 - rr))[:, None], REPEATS, axis=1)
    served = mat.served(use)
    d_normal = (normal - served).mean(axis=1)
    return {
        "F1": round(float(served.mean()), 4),
        "RR": round(float(use.mean()), 4),
        "diff_normal_minus_QB": round(float(d_normal.mean()), 4),
        "diff_normal_minus_QB_ci95": per_draw_ci(d_normal, TABLE12_BOOT, np.random.default_rng(SEED)),
    }


def exchange_row(mat: RepeatMatrices, tau: float, name: str = "BeneRAG") -> dict:
    """Table 12 row of the router on the original questions (original, exchanged, varying subset, Q-B)."""
    use = mat.scores[name] > tau
    normal, exchanged = mat.served(use), mat.exchanged(use)
    rr = float(use.mean())
    d = (normal - exchanged).mean(axis=1)
    changed = use.min(axis=1) != use.max(axis=1)
    return {
        "tau": tau,
        "decision_changed_q": round(share_changed(use.tolist()), 4),
        "swap_analytic_vs_empirical_max_abs_diff": round(permutation_check(mat, use), 4),
        "normal": {"F1": round(float(normal.mean()), 4), "RR": round(rr, 4)},
        "within_question_swap": {"F1": round(float(exchanged.mean()), 4)},
        "diff_normal_minus_swap": round(float(d.mean()), 4),
        "diff_ci95": per_draw_ci(d, TABLE12_BOOT, np.random.default_rng(SEED)),
        "n_decision_changed_questions": int(changed.sum()),
        "F1_normal_on_changed_q": round(float(normal[changed].mean()), 4) if changed.any() else None,
        "F1_swap_on_changed_q": round(float(exchanged[changed].mean()), 4) if changed.any() else None,
        "Q-B_question_only_RR_matched": question_only_matched(mat, normal, rr),
    }


def decision_exchange_table(rows: pd.DataFrame, score_columns: Mapping[str, str], tau: float) -> dict:
    """Table 12 on the original questions: answer and label change rates and BeneRAG's exchange comparison."""
    mat = RepeatMatrices(rows[rows["source"].eq("original")], score_columns)
    return {
        "n_questions": mat.n,
        "repeats": REPEATS,
        "answer_changed_q": round(share_changed(mat.answers.tolist()), 4),
        "benefit_label_changed_q": round(share_changed(mat.benefit.tolist()), 4),
        "BeneRAG": exchange_row(mat, tau),
    }


def concordance(score: np.ndarray, benefit: np.ndarray) -> float:
    """Concordant positive-negative pairs of one question (ties count one half)."""
    d = score[benefit][:, None] - score[~benefit][None, :]
    return float((d > 0).sum() + 0.5 * (d == 0).sum())


def within_auroc(
    mat: RepeatMatrices, rows: Sequence[str] = AUROC_ROWS, contrasts: Sequence[tuple[str, str]] = CONTRASTS
) -> dict:
    """Pooled within-question AUROC of the listed scores and the listed differences, with question-cluster bootstrap
    CIs, over the label-varying questions; contrasts whose scores are missing are skipped."""
    idx = np.where(mat.benefit.min(axis=1) != mat.benefit.max(axis=1))[0]
    if len(idx) < 2:
        return {"note": "fewer than 2 label-varying questions"}
    contrasts = [(a, b) for a, b in contrasts if a in mat.scores and b in mat.scores]
    names = [k for k in mat.scores if k in rows or any(k in pair for pair in contrasts)]
    concordant = {k: np.array([concordance(mat.scores[k][i], mat.benefit[i]) for i in idx]) for k in names}
    pairs = np.array([mat.benefit[i].sum() * (~mat.benefit[i]).sum() for i in idx], float)
    weights = per_draw_bootstrap_counts(len(idx), CLUSTER_BOOT, np.random.default_rng(SEED))
    point = {k: float(c.sum() / pairs.sum()) for k, c in concordant.items()}
    boots = {k: (weights @ c) / (weights @ pairs) for k, c in concordant.items()}
    return {
        "n_pairs": int(pairs.sum()),
        "auroc": {
            k: {"pooled_AUROC": point[k], "pooled_ci95": np.percentile(boots[k], [2.5, 97.5]).tolist()}
            for k in rows
            if k in point
        },
        "contrasts": {
            f"{a} - {b}": {
                "pooled_diff": float(point[a] - point[b]),
                "pooled_ci95": np.percentile(boots[a] - boots[b], [2.5, 97.5]).tolist(),
            }
            for a, b in contrasts
        },
    }


def exchange_summary(mat: RepeatMatrices, tau: float, name: str = "BeneRAG") -> dict:
    """Original minus exchanged F1 of the router on all questions of the subset, with a question-bootstrap CI."""
    use = mat.scores[name] > tau
    d = (mat.served(use) - mat.exchanged(use)).mean(1)
    draws = np.concatenate(
        [d[idx].mean(1) for idx in bootstrap_index_blocks(mat.n, CLUSTER_BOOT, SEED, EXCHANGE_CHUNK)]
    )
    return {"diff": float(d.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def subset_summary(
    rows: pd.DataFrame,
    score_columns: Mapping[str, str],
    auroc_rows: Sequence[str] = AUROC_ROWS,
    contrasts: Sequence[tuple[str, str]] = CONTRASTS,
) -> tuple[RepeatMatrices, dict]:
    """Questions, label-varying questions and within-question AUROC of one subset."""
    mat = RepeatMatrices(rows, score_columns)
    varying = mat.benefit.min(axis=1) != mat.benefit.max(axis=1)
    return mat, {
        "n_questions": mat.n,
        "n_label_varying": int(varying.sum()),
        **within_auroc(mat, auroc_rows, contrasts),
    }


def repeated_observation_tables(rows: pd.DataFrame, score_columns: Mapping[str, str], tau: float) -> dict:
    """Table 12 (original questions) and Table F.1 (all questions, with the decision exchange; the BeneRAG - F-C
    difference on the extension questions)."""
    mat, every = subset_summary(rows, score_columns)
    every["decision_exchange"] = exchange_summary(mat, tau)
    extension = rows[rows["source"].eq("extension")]
    table_f1 = {
        "all": every,
        "extension": subset_summary(extension, score_columns, (), CONTRASTS[:1])[1] if len(extension) else None,
    }
    return {"table12": decision_exchange_table(rows, score_columns, tau), "tableF1": table_f1}
