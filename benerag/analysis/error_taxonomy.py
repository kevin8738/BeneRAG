"""Rule-based error subtypes and their F1 contributions (Appendix I.1, Tables I.1-I.4).

Every rule is deterministic over cached outputs and is applied in one fixed order to the errors of both policies
being compared: the frozen router (BeneRAG) and the common correctness router F-C ranked to the same number of
retrievals.

Per question: a0 = normalized majority of the first three no-retrieval samples, a1 = the retrieval answer,
y0 / y1 = their stored token F1, "correct" = F1 >= 0.5, k = number of the five no-retrieval samples that are correct.
"Contains" is a whole-word match after answer normalization.

Harmful invocation (retrieve, y1 < y0; Eq. (12)), first matching rule:
  expression_mismatch   a0 and a1 both correct, or one contains the other
  poor_retrieval        the 700-character context contains no reference alias
                        (split: a1 occurs in a displayed distractor chunk and not in the own chunk -> pulled by a
                        distractor; otherwise no support)
  conflicting_evidence  a1 wrong and pulled by a distractor (flagged uncertain when a1 is a short answer)
  reasoning_error       a1 wrong
  other                 everything else
Missed benefit (skip, y1 - y0 > 0.05; Eq. (11)), first matching rule:
  expression_mismatch, missing_knowledge (k = 0; split by alias in context), recall_failure (a0 wrong), other.
Attribute of harmful cases: a0 was already correct (a correct answer overwritten by retrieval).

Contributions are paired question-bootstrap differences (B = 10,000, seed 42) of F-C minus router error loss, so a
positive value means the router loses less F1 in that subtype. The subtype rows plus the sub-margin skip term
(0 < y1 - y0 <= 0.05, not counted as an error) add up exactly to the total router - F-C F1 difference.

Chunk provenance (which displayed chunk comes from the question's own document) rebuilds the query-specific BM25
distractor context step by step and asserts that the rebuilt context equals the cached one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
import pandas as pd

from benerag.analysis.errors import (
    CORRECT_F1,
    ERROR_TYPES,
    HARMFUL,
    MISSED,
    SOURCE_COLUMNS,
    RoundedCI,
    contains,
    error_masks,
    first_three_majority,
    is_short_answer,
    matched_count_mask,
    paired_cis,
)
from benerag.data.chunking import document_chunks
from benerag.data.distractors import NO_DOCUMENT, DistractorPool, assemble_context, dataset_pool, distinct_documents
from benerag.io import read_table
from benerag.labels import BENEFIT_EPS
from benerag.text import parse_gold_answers, parse_list, token_f1

ROUTER, FC = "router", "fc_matched"
POLICIES = (ROUTER, FC)

POOR, CONFLICT, REASON, EXPRESSION, OTHER = (
    "poor_retrieval",
    "conflicting_evidence",
    "reasoning_error",
    "expression_mismatch",
    "other",
)
MISSING, RECALL = "missing_knowledge", "recall_failure"
PULLED, NO_SUPPORT = "pulled_by_distractor", "no_support_other"
ALIAS_IN, ALIAS_OUT = "alias_in_context", "alias_not_in_context"
MISSING_IN, MISSING_OUT = f"{MISSING}_{ALIAS_IN}", f"{MISSING}_{ALIAS_OUT}"
HARMFUL_CATEGORIES = (POOR, CONFLICT, REASON, EXPRESSION, OTHER)
MISSED_CATEGORIES = (MISSING, RECALL, EXPRESSION, OTHER)
FINE_CATEGORIES = {
    HARMFUL: (PULLED, NO_SUPPORT, CONFLICT, REASON, EXPRESSION, OTHER),
    MISSED: (MISSING_IN, MISSING_OUT, RECALL, EXPRESSION, OTHER),
}
SUBTOTAL, OVERWRITTEN = "subtotal", "attribute/previously_correct_overwritten"
N_SAMPLES = 5


# ----------------------------------------------------------------------------- case frame
class CaseItem(TypedDict):
    qid: str
    dataset: str
    gold: Sequence[str]
    samples: Sequence[str]
    y0: float
    y1: float
    a1: str


def case_rows(items: Iterable[CaseItem], contexts: Mapping[str, str]) -> tuple[pd.DataFrame, float]:
    """Per-question case frame and the largest |F1 rescoring - stored F1| of a0 and a1.

    Each item has qid, dataset, gold (aliases), samples (five no-retrieval samples), y0, y1 and a1.
    """
    rows, max_err = [], 0.0
    for item in items:
        gold, samples = item["gold"], [str(s) for s in item["samples"]]
        if len(samples) != N_SAMPLES:
            raise ValueError(f"{item['qid']}: {len(samples)} no-retrieval samples, expected {N_SAMPLES}")
        a0, a1 = first_three_majority(samples), str(item["a1"])
        y0, y1 = float(item["y0"]), float(item["y1"])
        max_err = max(max_err, abs(token_f1(a0, gold) - y0), abs(token_f1(a1, gold) - y1))
        correct = [token_f1(s, gold) >= CORRECT_F1 for s in samples]
        rows.append(
            {
                "qid": item["qid"],
                "dataset": item["dataset"],
                "y0": y0,
                "y1": y1,
                "a0": a0,
                "a1": a1,
                "n_samples_correct": sum(correct),
                "n_correct_first3": sum(correct[:3]),
                "ctx_has_gold": any(contains(contexts[item["qid"]], g) for g in gold),
                "artifact_proxy": bool((y0 >= CORRECT_F1 and y1 >= CORRECT_F1) or contains(a0, a1) or contains(a1, a0)),
                "a1_short_answer": is_short_answer(a1),
            }
        )
    if max_err >= 1e-9:
        raise ValueError(f"branch rescoring mismatch {max_err}")
    return pd.DataFrame(rows), max_err


def chunk_hits(
    cases: pd.DataFrame, provenance: Mapping[str, Sequence[tuple[bool, str]]], eligible: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Whether a1 occurs in a displayed own chunk / distractor chunk, for the harmful-eligible questions."""
    own_hit, dist_hit = np.zeros(len(cases), bool), np.zeros(len(cases), bool)
    for i in np.flatnonzero(eligible):
        for is_own, text in provenance[cases.qid.iat[i]]:
            if contains(text, cases.a1.iat[i]):
                (own_hit if is_own else dist_hit)[i] = True
    return own_hit, dist_hit


# ----------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class CaseArrays:
    """Per-question inputs of the rules."""

    y0: np.ndarray
    y1: np.ndarray
    gold_ctx: np.ndarray
    short: np.ndarray
    n_correct: np.ndarray
    follows: np.ndarray
    artifact: np.ndarray

    @property
    def harm_eligible(self) -> np.ndarray:
        return self.y1 < self.y0

    @property
    def miss_eligible(self) -> np.ndarray:
        return self.y1 - self.y0 > BENEFIT_EPS


def assign_categories(c: CaseArrays) -> dict[str, np.ndarray]:
    """Category, subcategory and fine label of every harmful-eligible and missed-eligible question."""
    a1_wrong, a0_wrong = c.y1 < CORRECT_F1, c.y0 < CORRECT_F1
    harm = np.where(
        c.harm_eligible,
        np.select(
            [c.artifact, ~c.gold_ctx, a1_wrong & c.follows, a1_wrong], [EXPRESSION, POOR, CONFLICT, REASON], OTHER
        ),
        "",
    )
    miss = np.where(
        c.miss_eligible, np.select([c.artifact, c.n_correct == 0, a0_wrong], [EXPRESSION, MISSING, RECALL], OTHER), ""
    )
    out = {
        HARMFUL: harm,
        MISSED: miss,
        "harmful_sub": np.where(harm == POOR, np.where(c.follows, PULLED, NO_SUPPORT), ""),
        "missed_sub": np.where(miss == MISSING, np.where(c.gold_ctx, ALIAS_IN, ALIAS_OUT), ""),
        "conflict_uncertain_short_answer": (harm == CONFLICT) & c.short,
    }
    out["harmful_fine"] = np.where(out["harmful_sub"] != "", out["harmful_sub"], harm)
    out["missed_fine"] = np.where(
        out["missed_sub"] == ALIAS_IN, MISSING_IN, np.where(out["missed_sub"] == ALIAS_OUT, MISSING_OUT, miss)
    )
    return out


def category_counts(
    labels: Mapping[str, np.ndarray], harmful: np.ndarray, missed: np.ndarray, short: np.ndarray, a0_ok: np.ndarray
) -> dict[str, object]:
    """Error counts of one policy by category, with the poor-retrieval, conflict and missing-knowledge splits."""
    harm_cat, miss_cat = labels[HARMFUL], labels[MISSED]

    def count(mask: np.ndarray) -> int:
        return int(mask.sum())

    return {
        "harmful": {k: count(harmful & (harm_cat == k)) for k in HARMFUL_CATEGORIES},
        "harmful_total": count(harmful),
        "missed": {k: count(missed & (miss_cat == k)) for k in MISSED_CATEGORIES},
        "missed_total": count(missed),
        "poor_retrieval_split": {
            PULLED: count(harmful & (labels["harmful_sub"] == PULLED)),
            NO_SUPPORT: count(harmful & (labels["harmful_sub"] == NO_SUPPORT)),
            f"{PULLED}_short_answer": count(harmful & (labels["harmful_sub"] == PULLED) & short),
        },
        "conflict": {
            "with_short_answers": count(harmful & (harm_cat == CONFLICT)),
            "conflict_uncertain_short_answer": count(harmful & labels["conflict_uncertain_short_answer"]),
            "without_short_answers": count(harmful & (harm_cat == CONFLICT) & ~short),
        },
        "missing_knowledge_split": {
            ALIAS_IN: count(missed & (labels["missed_sub"] == ALIAS_IN)),
            ALIAS_OUT: count(missed & (labels["missed_sub"] == ALIAS_OUT)),
        },
        "a0_was_correct": {
            **{k: count(harmful & (harm_cat == k) & a0_ok) for k in HARMFUL_CATEGORIES},
            "total": count(harmful & a0_ok),
        },
    }


def contribution_specs(
    labels: Mapping[str, np.ndarray], short: np.ndarray, a0_ok: np.ndarray
) -> list[tuple[str, str, np.ndarray, bool]]:
    """(error type, row name, selection, part of the exact partition) of every contribution row, in table order."""
    harm_cat, miss_cat = labels[HARMFUL], labels[MISSED]
    every = np.ones(len(harm_cat), bool)
    return [
        (HARMFUL, POOR, harm_cat == POOR, True),
        (HARMFUL, f"{POOR}/{PULLED}", labels["harmful_sub"] == PULLED, False),
        (HARMFUL, f"{POOR}/{NO_SUPPORT}", labels["harmful_sub"] == NO_SUPPORT, False),
        (HARMFUL, CONFLICT, harm_cat == CONFLICT, True),
        (HARMFUL, f"{CONFLICT}/without_short_answers", (harm_cat == CONFLICT) & ~short, False),
        (HARMFUL, REASON, harm_cat == REASON, True),
        (HARMFUL, EXPRESSION, harm_cat == EXPRESSION, True),
        (HARMFUL, OTHER, harm_cat == OTHER, True),
        (HARMFUL, SUBTOTAL, every, False),
        (HARMFUL, OVERWRITTEN, a0_ok, False),
        (MISSED, MISSING, miss_cat == MISSING, True),
        (MISSED, f"{MISSING}/{ALIAS_IN}", labels["missed_sub"] == ALIAS_IN, False),
        (MISSED, f"{MISSING}/{ALIAS_OUT}", labels["missed_sub"] == ALIAS_OUT, False),
        (MISSED, RECALL, miss_cat == RECALL, True),
        (MISSED, EXPRESSION, miss_cat == EXPRESSION, True),
        (MISSED, OTHER, miss_cat == OTHER, True),
        (MISSED, SUBTOTAL, every, False),
    ]


class Contribution(TypedDict):
    error: str
    row: str
    router: int
    fc_matched: int
    count_diff: int
    count_diff_ci95: list[int]
    F1_advantage: RoundedCI


def contribution_table(
    specs: Sequence[tuple[str, str, np.ndarray, bool]], errors: Mapping[str, tuple], y0: np.ndarray, y1: np.ndarray
) -> tuple[list[Contribution], float]:
    """Router and F-C error counts per row, count difference and F1 contribution with paired CIs.

    Returns the rows and the sum of the contributions of the partition rows.
    """
    n = len(y0)
    loss = {HARMFUL: y0 - y1, MISSED: y1 - y0}
    position = {HARMFUL: 0, MISSED: 1}
    diffs, partition, parts = {}, 0.0, []
    for i, (kind, _name, sel, part) in enumerate(specs):
        ib = (errors[ROUTER][position[kind]] & sel).astype(float)
        ic = (errors[FC][position[kind]] & sel).astype(float)
        diffs[f"count{i}"], diffs[f"f1{i}"] = ib - ic, (ic - ib) * loss[kind]
        parts.append((ib, ic))
        if part:
            partition += float(((ic - ib) * loss[kind]).mean())
    cis = paired_cis(diffs)
    rows: list[Contribution] = []
    for i, (kind, name, _sel, _part) in enumerate(specs):
        ib, ic = parts[i]
        count = cis[f"count{i}"]
        rows.append(
            {
                "error": kind,
                "row": name,
                ROUTER: int(ib.sum()),
                FC: int(ic.sum()),
                "count_diff": int(round(count["diff"] * n)),
                "count_diff_ci95": [int(round(v * n)) for v in count["ci95"]],
                "F1_advantage": cis[f"f1{i}"],
            }
        )
    return rows, partition


def by_dataset_table(
    datasets: np.ndarray,
    labels: Mapping[str, np.ndarray],
    errors: Mapping[str, tuple],
    total_vec: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
) -> dict[str, object]:
    """Fine-category error counts, F1 difference and alias-in-context missing-knowledge contribution per dataset."""
    in_ctx = labels["missed_fine"] == MISSING_IN
    missing_vec = ((errors[FC][1] & in_ctx).astype(float) - (errors[ROUTER][1] & in_ctx).astype(float)) * (y1 - y0)
    out = {}
    for name in sorted(set(datasets)):
        sel = datasets == name
        entry: dict[str, object] = {"n": int(sel.sum())}
        for policy in POLICIES:
            harmful, missed = errors[policy]
            entry[policy] = {
                HARMFUL: {
                    k: int((sel & harmful & (labels["harmful_fine"] == k)).sum()) for k in FINE_CATEGORIES[HARMFUL]
                },
                MISSED: {k: int((sel & missed & (labels["missed_fine"] == k)).sum()) for k in FINE_CATEGORIES[MISSED]},
            }
        cis = paired_cis({"total": total_vec[sel], "missing": missing_vec[sel]})
        entry["F1_difference"], entry["missing_gold_F1_advantage"] = cis["total"], cis["missing"]
        out[name] = entry
    return out


# ----------------------------------------------------------------------------- taxonomy of one generator
class PolicyComparison(TypedDict):
    rows: list[Contribution]
    sub_margin_skips_F1_advantage: RoundedCI
    total_F1_difference: RoundedCI


class TaxonomyResult(TypedDict):
    matched_k: int
    RR: float
    policy_F1: dict[str, float]
    eligible: dict[str, int]
    distributions: dict[str, dict[str, object]]
    router_minus_fc: PolicyComparison
    partition_identity_abs_error: float
    by_dataset: dict[str, object]
    sub_margin_exact: float
    rescoring_max_abs_error: NotRequired[float]
    largest_positive_contribution: NotRequired[str]


def taxonomy(
    cases: pd.DataFrame,
    provenance: Mapping[str, Sequence[tuple[bool, str]]],
    use_router: np.ndarray,
    fc_scores: np.ndarray,
) -> tuple[TaxonomyResult, pd.DataFrame]:
    """Router vs F-C at the router's retrieval count: counts, subtype contributions and the case frame."""
    cases = cases.copy()
    y0, y1 = cases.y0.to_numpy(), cases.y1.to_numpy()
    short, a0_ok = cases.a1_short_answer.to_numpy(), y0 >= CORRECT_F1
    own_hit, dist_hit = chunk_hits(cases, provenance, y1 < y0)
    follows = dist_hit & ~own_hit
    cases["a1_in_own_chunk"], cases["a1_in_distractor_chunk"], cases["a1_follows_distractor"] = (
        own_hit,
        dist_hit,
        follows,
    )
    cases["a0_was_correct"] = (y1 < y0) & a0_ok

    use_router = np.asarray(use_router, bool)
    use = {ROUTER: use_router, FC: matched_count_mask(fc_scores, int(use_router.sum()))}
    errors = {}
    for policy, mask in use.items():
        errors[policy] = error_masks(mask, y0, y1)
        cases[f"use_{policy}"] = mask
        cases[f"error_{policy}"] = np.where(errors[policy][0], HARMFUL, np.where(errors[policy][1], MISSED, ""))
    arrays = CaseArrays(
        y0=y0,
        y1=y1,
        gold_ctx=cases.ctx_has_gold.to_numpy(),
        short=short,
        n_correct=cases.n_samples_correct.to_numpy(),
        follows=follows,
        artifact=cases.artifact_proxy.to_numpy(bool),
    )
    labels = assign_categories(arrays)

    rows, partition = contribution_table(contribution_specs(labels, short, a0_ok), errors, y0, y1)
    small = (y1 - y0 > 0) & (y1 - y0 <= BENEFIT_EPS)

    def sub_margin(mask: np.ndarray) -> np.ndarray:
        return (~mask & small) * (y1 - y0)

    total_vec = np.where(use[ROUTER], y1, y0) - np.where(use[FC], y1, y0)
    identity = abs(partition + float((sub_margin(use[FC]) - sub_margin(use[ROUTER])).mean()) - float(total_vec.mean()))
    if identity >= 1e-12:
        raise AssertionError(f"subtype contributions do not add up to the total difference ({identity})")
    totals = paired_cis({"sub": sub_margin(use[FC]) - sub_margin(use[ROUTER]), "total": total_vec})

    def f1(mask: np.ndarray) -> float:
        return float(np.where(mask, y1, y0).mean())

    k = cases.n_samples_correct.to_numpy()
    delta = y1 - y0
    ub, uc = use[ROUTER].astype(int), use[FC].astype(int)
    result: TaxonomyResult = {
        "matched_k": int(use[ROUTER].sum()),
        "RR": round(float(use[ROUTER].mean()), 4),
        "policy_F1": {
            ROUTER: round(f1(use[ROUTER]), 4),
            FC: round(f1(use[FC]), 4),
            "always_rag": round(float(y1.mean()), 4),
            "always_llm": round(float(y0.mean()), 4),
        },
        "eligible": {
            "harmful_eligible": int((y1 < y0).sum()),
            "missed_eligible": int((y1 - y0 > BENEFIT_EPS).sum()),
            "knowledge_gap_0of5": int((k == 0).sum()),
            "knowledge_gap_0of3_first3": int((cases.n_correct_first3.to_numpy() == 0).sum()),
        },
        "distributions": {p: category_counts(labels, *errors[p], short, a0_ok) for p in POLICIES},
        "router_minus_fc": {
            "rows": rows,
            "sub_margin_skips_F1_advantage": totals["sub"],
            "total_F1_difference": totals["total"],
        },
        "partition_identity_abs_error": identity,
        "by_dataset": by_dataset_table(cases.dataset.to_numpy(), labels, errors, total_vec, y0, y1),
        "sub_margin_exact": float(((ub - uc) * delta * ((delta > 0) & (delta <= BENEFIT_EPS))).mean()),
    }
    for kind in ERROR_TYPES:
        cases[f"{kind}_cat"], cases[f"{kind}_sub"] = labels[kind], labels[f"{kind}_sub"]
    cases["conflict_uncertain_short_answer"] = labels["conflict_uncertain_short_answer"]
    return result, cases


# ----------------------------------------------------------------------------- tables from the case frames
# (label, error type or term, category, subcategory) of the exact-contribution table (Table I.3).
EXACT_ROWS = (
    ("Missing knowledge, alias present", MISSED, MISSING, ALIAS_IN),
    ("Missing knowledge, alias absent", MISSED, MISSING, ALIAS_OUT),
    ("Recall failure", MISSED, RECALL, None),
    ("Expression mismatch (missed)", MISSED, EXPRESSION, None),
    ("Missed subtotal", MISSED, None, None),
    ("Poor retrieval", HARMFUL, POOR, None),
    ("Conflicting evidence", HARMFUL, CONFLICT, None),
    ("Reasoning error", HARMFUL, REASON, None),
    ("Expression mismatch (harmful)", HARMFUL, EXPRESSION, None),
    ("Harmful subtotal", HARMFUL, None, None),
    ("Sub-margin skip term", "sub_margin", None, None),
    ("Total dF1", "total", None, None),
    ("Previously correct answer overwritten", "attribute", None, None),
)


def _policy_arrays(cases: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = (cases.y1 - cases.y0).to_numpy()
    return delta, cases[f"use_{ROUTER}"].to_numpy().astype(bool), cases[f"use_{FC}"].to_numpy().astype(bool)


def _total_term(cases: pd.DataFrame, _category: str | None, _sub: str | None) -> float:
    delta, ub, uc = _policy_arrays(cases)
    return np.mean((ub.astype(int) - uc.astype(int)) * delta)


def _sub_margin_term(cases: pd.DataFrame, _category: str | None, _sub: str | None) -> float:
    delta, ub, uc = _policy_arrays(cases)
    return np.mean((ub.astype(int) - uc.astype(int)) * delta * ((delta > 0) & (delta <= BENEFIT_EPS)))


def _error_term(kind: str, attribute: bool) -> Callable[[pd.DataFrame, str | None, str | None], float]:
    def term(cases: pd.DataFrame, category: str | None, sub: str | None) -> float:
        delta, _, _ = _policy_arrays(cases)
        mask = (cases[f"{kind}_cat"] == category).to_numpy() if category else np.ones(len(cases), bool)
        if sub:
            mask = mask & (cases[f"{kind}_sub"] == sub).to_numpy()
        if attribute:
            mask = mask & cases["a0_was_correct"].to_numpy().astype(bool)
        eb = (cases[f"error_{ROUTER}"] == kind).to_numpy() & mask
        ec = (cases[f"error_{FC}"] == kind).to_numpy() & mask
        return np.mean((ec.astype(int) - eb.astype(int)) * (delta if kind == MISSED else -delta))

    return term


EXACT_TERMS: dict[str, Callable[[pd.DataFrame, str | None, str | None], float]] = {
    "total": _total_term,
    "sub_margin": _sub_margin_term,
    MISSED: _error_term(MISSED, False),
    HARMFUL: _error_term(HARMFUL, False),
    "attribute": _error_term(HARMFUL, True),
}


def exact_contributions(cases: pd.DataFrame) -> list[float]:
    """Unrounded contribution of every ``EXACT_ROWS`` row to router - F-C F1, from a case frame."""
    return [float(EXACT_TERMS[kind](cases, category, sub)) for _label, kind, category, sub in EXACT_ROWS]


def matched_rate_row(cases: pd.DataFrame, result: TaxonomyResult) -> dict[str, object]:
    """Branch F1, router RR / F1, F-C F1 at the matched count and router - F-C (CI from the taxonomy result)."""
    y0, y1 = cases.y0.astype(float).to_numpy(), cases.y1.astype(float).to_numpy()
    _, ub, uc = _policy_arrays(cases)
    total = result["router_minus_fc"]["total_F1_difference"]
    diff = float(np.mean((ub.astype(int) - uc.astype(int)) * (y1 - y0)))
    if abs(diff - total["diff"]) >= 0.000051:
        raise AssertionError(f"case-frame difference {diff} does not match the taxonomy result {total['diff']}")
    return {
        "matched_k": int(result["matched_k"]),
        "always_llm_F1": float(np.mean(y0)),
        "always_rag_F1": float(np.mean(y1)),
        "RR_router": float(np.mean(ub)),
        "F1_router": float(np.mean(np.where(ub, y1, y0))),
        "F1_fc_matched": float(np.mean(np.where(uc, y1, y0))),
        "router_minus_fc": diff,
        "router_minus_fc_ci95": total["ci95"],
    }


# Rows considered for "largest positive contribution": the missed and harmful subtypes (no subtotals).
CONTRIBUTION_LABELS = (
    ((MISSED, f"{MISSING}/{ALIAS_IN}"), "Missing knowledge, alias present"),
    ((MISSED, f"{MISSING}/{ALIAS_OUT}"), "Missing knowledge, alias absent"),
    ((MISSED, RECALL), "Recall failure"),
    ((MISSED, EXPRESSION), "Expression mismatch (missed)"),
    ((MISSED, OTHER), "Other (missed)"),
    ((HARMFUL, POOR), "Poor retrieval"),
    ((HARMFUL, CONFLICT), "Conflicting evidence"),
    ((HARMFUL, REASON), "Reasoning error"),
    ((HARMFUL, EXPRESSION), "Expression mismatch (harmful)"),
    ((HARMFUL, OTHER), "Other (harmful)"),
)


def largest_positive_contribution(result: TaxonomyResult) -> str:
    """Label of the subtype with the largest (four-decimal) F1 contribution (the largest positive contribution per
    generator of Section 4.3); the first one wins ties."""
    rows = {(r["error"], r["row"]): r for r in result["router_minus_fc"]["rows"]}
    return max(CONTRIBUTION_LABELS, key=lambda kl: rows[kl[0]]["F1_advantage"]["diff"])[1]


# ----------------------------------------------------------------------------- generator inputs
@dataclass
class GeneratorSpec:
    """Where one generator's cached outputs live.

    ``branch_table``: CSV with qid, dataset, gold_answers, llm_answers (five samples), rag_answer, llm_f1, rag_f1.
    Otherwise the outputs are read from ``samples`` (JSONL qid, samples), ``extra_samples`` (JSONL qid,
    samples_4_5), ``rag_answers`` (JSONL qid, answer) and the reference aliases from ``gold`` (CSV qid,
    gold_answers). ``outcomes`` (CSV qid, dataset, llm_f1, rag_f1) overrides the stored branch F1 when given.
    ``scores`` / ``fc_scores`` are (CSV path, column) of the router and the common correctness router.
    """

    name: str
    scores: tuple[str, str]
    fc_scores: tuple[str, str]
    branch_table: str | None = None
    outcomes: str | None = None
    gold: str | None = None
    samples: str | None = None
    extra_samples: str | None = None
    rag_answers: str | None = None
    label: str = ""

    @classmethod
    def from_dict(cls, name: str, spec: Mapping[str, object]) -> GeneratorSpec:
        """Spec from a JSON mapping; unknown keys are ignored."""

        def score_column(key: str) -> tuple[str, str]:
            pair = spec[key]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
                raise ValueError(f"{name}: {key} must contain a file path and a column name")
            return pair[0], pair[1]

        result = cls(name=name, scores=score_column("scores"), fc_scores=score_column("fc_scores"))
        for field in fields(cls):
            if field.name not in {"name", "scores", "fc_scores"} and field.name in spec:
                setattr(result, field.name, spec[field.name])
        return result


TEXT_DTYPES = {c: str for c in ("qid", "dataset", "question", "gold_answers", "llm_answers", "rag_answer")}


def read_branch_rows(
    path: str | Path, qids: Sequence[str], columns: Sequence[str], chunksize: int = 20000
) -> pd.DataFrame:
    """Rows of a (large) branch-output CSV for ``qids``, text columns read verbatim, indexed by qid."""
    want = set(qids)
    text_columns = [c for c in columns if c in TEXT_DTYPES]
    parts = [
        chunk[chunk.qid.isin(want)]
        for chunk in pd.read_csv(
            path,
            usecols=pd.Index(columns),
            dtype=dict.fromkeys(text_columns, str),
            keep_default_na=False,
            chunksize=chunksize,
        )
    ]
    rows = pd.concat(parts, ignore_index=True)
    if not rows.qid.is_unique or set(rows.qid) != want:
        raise ValueError(f"{path} does not cover the {len(want)} requested questions exactly once")
    return rows.set_index("qid").loc[list(qids)]


def source_rows(
    branch_table: str | Path, frame_path: str | Path, qids: Sequence[str], columns: Sequence[str] = SOURCE_COLUMNS
) -> pd.DataFrame:
    """Source-generator branch outputs of ``qids`` (stored F1 values) with the router-frame sample agreement
    (K = 3) and verbalized confidence, in ``qids`` order with a ``qid`` column."""
    rows = read_branch_rows(branch_table, qids, columns)
    frame = pd.read_parquet(frame_path, columns=["qid", "agreement_rate", "self_confidence_score"])
    frame["qid"] = frame.qid.astype(str)
    features = frame.set_index("qid").loc[list(qids)]
    return rows.assign(
        agreement=features.agreement_rate.to_numpy(float), conf=features.self_confidence_score.to_numpy(float)
    ).reset_index()


def read_test_jsonl(path: str | Path) -> dict[str, dict]:
    """qid -> record of the test rows of a JSONL file (rows without a ``set`` field count as test)."""
    out = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("set", "test") != "test":
                continue
            if record["qid"] in out:
                raise ValueError(f"{path}: duplicate qid {record['qid']}")
            out[record["qid"]] = record
    return out


def _outcome_table(path: str | Path, qids: Sequence[str]) -> pd.DataFrame:
    return read_table(path).set_index("qid").loc[list(qids)]


def _qid_rows(frame: pd.DataFrame) -> Iterable[tuple[str, pd.Series]]:
    # Both loaders select their string qid index in the requested order.
    return cast(Iterable[tuple[str, pd.Series]], frame.iterrows())


def _branch_items(spec: GeneratorSpec, qids: Sequence[str]) -> list[CaseItem]:
    if spec.branch_table is None:
        raise ValueError(f"{spec.name}: missing branch table")
    rows = read_branch_rows(spec.branch_table, qids, SOURCE_COLUMNS)
    if spec.outcomes:
        outcomes = _outcome_table(spec.outcomes, qids)
        if not (outcomes.dataset.to_numpy() == rows.dataset.to_numpy()).all():
            raise ValueError(f"{spec.outcomes}: datasets differ from {spec.branch_table}")
        rows = rows.assign(llm_f1=outcomes.llm_f1.to_numpy(float), rag_f1=outcomes.rag_f1.to_numpy(float))
    return [
        {
            "qid": q,
            "dataset": r.dataset,
            "gold": parse_gold_answers(r.gold_answers),
            "samples": parse_list(r.llm_answers),
            "y0": float(r.llm_f1),
            "y1": float(r.rag_f1),
            "a1": r.rag_answer,
        }
        for q, r in _qid_rows(rows)
    ]


@lru_cache(maxsize=2)
def _gold_column(path: str, qids: tuple[str, ...]) -> pd.Series:
    return read_branch_rows(path, qids, ["qid", "gold_answers"]).gold_answers


def _extra_samples(record: Mapping[str, Sequence[str]]) -> list[str]:
    """Samples 4-5 of a target (API records ``samples_4_5``, local generation records ``samples``)."""
    return list(record["samples_4_5"] if "samples_4_5" in record else record["samples"])


def _observation_items(spec: GeneratorSpec, qids: Sequence[str]) -> list[CaseItem]:
    if (
        spec.gold is None
        or spec.outcomes is None
        or spec.samples is None
        or spec.rag_answers is None
        or spec.extra_samples is None
    ):
        raise ValueError(
            f"{spec.name}: observation inputs require gold, outcomes, samples, rag_answers and extra_samples"
        )
    gold = _gold_column(spec.gold, tuple(qids))
    outcomes = _outcome_table(spec.outcomes, qids)
    samples, rag = read_test_jsonl(spec.samples), read_test_jsonl(spec.rag_answers)
    extra = read_test_jsonl(spec.extra_samples)
    return [
        {
            "qid": q,
            "dataset": r.dataset,
            "gold": parse_gold_answers(gold[q]),
            "samples": list(samples[q]["samples"]) + _extra_samples(extra[q]),
            "y0": float(r.llm_f1),
            "y1": float(r.rag_f1),
            "a1": rag[q]["answer"],
        }
        for q, r in _qid_rows(outcomes)
    ]


ITEM_LOADERS: dict[str, Callable[[GeneratorSpec, Sequence[str]], list[CaseItem]]] = {
    "branch_table": _branch_items,
    "observations": _observation_items,
}


def generator_items(spec: GeneratorSpec, qids: Sequence[str]) -> list[CaseItem]:
    """Per-question inputs of ``case_rows`` for one generator, in ``qids`` order."""
    return ITEM_LOADERS["branch_table" if spec.branch_table else "observations"](spec, qids)


# ----------------------------------------------------------------------------- chunk provenance
def displayed_chunks(pool: DistractorPool, question: object, document: object) -> tuple[str, list[tuple[bool, str]]]:
    """Canonical context and, per displayed top-3 chunk, (from the own document, part visible within 700 characters)."""
    own = document_chunks(document)
    if not own:
        return "", []
    assembly = assemble_context(pool, own, question, pool.doc_index.get(document, NO_DOCUMENT))
    return assembly.context, assembly.shown()


def chunk_provenance(
    corpus: pd.DataFrame, qids: Iterable[str], contexts: Mapping[str, str]
) -> dict[str, list[tuple[bool, str]]]:
    """Displayed-chunk origins of ``qids``; ``corpus`` has qid, dataset, question, source_document for all rows.

    Raises when a rebuilt context differs from the cached context.
    """
    want, out = set(qids), {}
    for _, group in corpus.groupby("dataset"):
        todo = group[group.qid.isin(want)]
        if todo.empty:
            continue
        pool = dataset_pool(distinct_documents(group))
        for row in todo.itertuples(index=False):
            context, shown = displayed_chunks(pool, row.question, row.source_document)
            if context != contexts[row.qid]:
                raise ValueError(f"rebuilt context differs from the cached context for {row.qid}")
            out[row.qid] = shown
    if set(out) != want:
        raise ValueError(f"no corpus row for {len(want - set(out))} questions")
    return out


def read_provenance(path: str | Path) -> dict[str, list[tuple[bool, str]]]:
    """qid -> [(is_own, visible text), ...] from a provenance JSONL file."""
    out = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            out[record["qid"]] = [(bool(is_own), text) for is_own, text in record["shown"]]
    return out


def read_contexts(path: str | Path, qids: Iterable[str]) -> dict[str, str]:
    """Cached retrieval contexts of ``qids`` from the context JSONL (qid, context)."""
    want, out = set(qids), {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            qid = str(record["qid"])
            if qid in want:
                if qid in out:
                    raise ValueError(f"{path}: duplicate qid {qid}")
                out[qid] = record["context"]
    if set(out) != want:
        raise ValueError(f"{path}: contexts missing for {len(want - set(out))} questions")
    return out
