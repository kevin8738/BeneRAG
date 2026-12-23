"""GPT-4.1 semantic re-evaluation (Table 1 of Section 4.3 and Appendix E.1).

A dataset-proportional sample of 1,000 canonical test questions is judged once: GPT-4.1 rates the no-retrieval answer
(normalized majority of samples 1-3) and the retrieval answer on a 0/1/2 scale, with the A/B order randomized.
Scoring is CPU only and reads the stored judgments: semantic accuracy counts rating 2, lenient accuracy rating >= 1;
the token-F1 benefit label is compared with the judge's semantic benefit (rag rating > llm rating); BeneRAG serves
the retrieval answer where its seed's validation-tau decision retrieves, for each training seed and on average.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from benerag.analysis.normalization import majority_of_first
from benerag.text import parse_gold_answers

JUDGE_MODEL = "gpt-4.1"
JUDGE_PARAMS = {"temperature": 0.0, "max_output_tokens": 200}
SAMPLE_SIZE = 1000
SAMPLE_SEED = 42
MAX_ATTEMPTS = 4
JUDGE_SYSTEM = (
    "You are grading short answers to a question against reference answers. "
    "Rate each candidate answer independently on this scale: "
    "2 = correct (semantically equivalent to a reference answer; paraphrases, "
    "aliases, different formatting, or extra correct detail are fine), "
    "1 = partially correct (contains a correct part but is incomplete, or mixes "
    "correct and incorrect content), "
    "0 = incorrect (contradicts the references, is unresponsive, or is a refusal). "
    "Judge meaning, not word overlap. "
    'Reply with ONLY a JSON object like {"A": 2, "B": 0}.'
)
JUDGE_USER = (
    "Question: {question}\n"
    "Reference answers (any one suffices): {golds}\n\n"
    "Answer A: {a}\n"
    "Answer B: {b}\n\n"
    "JSON ratings:"
)
_RATINGS = re.compile(r"\{[^{}]*\}", re.S)


def judged_sample(branches: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """Dataset-proportional sample (largest remainder) of the test rows, drawn per dataset from qid-sorted rows with a
    fresh ``default_rng(seed)``, sorted by qid, with the A/B order flag ``llm_is_A`` from ``default_rng(seed)``.

    ``branches`` holds the test rows in branch-output order with ``qid`` and ``dataset``.
    """
    counts = branches["dataset"].value_counts()
    exact = counts * n / len(branches)
    base = exact.astype(int)
    remainder = (exact - base).sort_values(ascending=False)
    for ds in remainder.index[: n - int(base.sum())]:
        base[ds] += 1
    parts = []
    for ds, k in base.items():
        rows = branches[branches["dataset"] == ds].sort_values("qid").reset_index(drop=True)
        rng = np.random.default_rng(seed)
        parts.append(rows.iloc[np.sort(rng.choice(len(rows), int(k), replace=False))])
    sample = pd.concat(parts).sort_values("qid").reset_index(drop=True)
    sample["llm_is_A"] = np.random.default_rng(seed).integers(0, 2, len(sample)).astype(bool)
    return sample


def judge_requests(sample: pd.DataFrame) -> list[dict]:
    """One request per sampled question: the no-retrieval and retrieval answers in the flagged A/B order."""
    requests = []
    columns = ["qid", "dataset", "question", "gold_answers", "llm_answers", "rag_answer", "llm_is_A"]
    for qid, dataset, question, gold_answers, llm_answers, rag_answer, llm_is_A in sample[columns].itertuples(
        index=False, name=None
    ):
        golds = [str(g) for g in parse_gold_answers(gold_answers) if str(g).strip()]
        llm, rag = str(majority_of_first(llm_answers)).strip(), str(rag_answer).strip()
        a, b = (llm, rag) if llm_is_A else (rag, llm)
        user = JUDGE_USER.format(
            question=str(question).strip(), golds=" | ".join(golds), a=a or "(empty)", b=b or "(empty)"
        )
        requests.append(
            {
                "qid": qid,
                "dataset": dataset,
                "llm_is_A": bool(llm_is_A),
                "system": JUDGE_SYSTEM,
                "user": user,
            }
        )
    return requests


def parse_ratings(text: str) -> tuple[int | None, int | None]:
    """(A, B) ratings from the first JSON object in the reply; (None, None) unless both are 0, 1 or 2."""
    match = _RATINGS.search(text)
    if not match:
        return None, None
    try:
        obj = json.loads(match.group(0))
        a, b = int(obj["A"]), int(obj["B"])
    except (ValueError, KeyError, TypeError):
        return None, None
    return (a, b) if a in (0, 1, 2) and b in (0, 1, 2) else (None, None)


def judge_one(client, request: Mapping, sleep: Callable[[float], None] = time.sleep) -> dict | None:
    """One GPT-4.1 judgment with up to four attempts; ratings are mapped back to the llm / rag answers."""
    response, ratings = None, (None, None)
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.responses.create(
                model=JUDGE_MODEL,
                input=[{"role": "system", "content": request["system"]}, {"role": "user", "content": request["user"]}],
                **JUDGE_PARAMS,
            )
            ratings = parse_ratings((response.output_text or "").strip())
            if ratings[0] is not None:
                break
        except Exception:
            if attempt == MAX_ATTEMPTS - 1:
                return None
            sleep(2 * (attempt + 1))
    if ratings[0] is None:
        return None
    a, b = ratings
    llm, rag = (a, b) if request["llm_is_A"] else (b, a)
    usage = getattr(response, "usage", None)
    return {
        "qid": request["qid"],
        "llm_rating": llm,
        "rag_rating": rag,
        "llm_is_A": request["llm_is_A"],
        "model_snapshot": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
    }


def judgment_table(records: Sequence[Mapping], qids: Sequence[str]) -> pd.DataFrame:
    """Stored judgments (last record per qid) in the order of ``qids``; raises if a qid was not judged."""
    table = pd.DataFrame(list(records)).drop_duplicates("qid", keep="last")
    table["qid"] = table["qid"].astype(str)
    return table.set_index("qid").loc[list(qids)].reset_index()


def router_free_metrics(judged: pd.DataFrame, token_benefit: np.ndarray) -> dict[str, float]:
    """Judge-only accuracies and the agreement of token-F1 benefit labels with semantic benefit."""
    semantic = (judged["rag_rating"] > judged["llm_rating"]).to_numpy(int)
    return {
        "benefit_label_agreement": float((semantic == token_benefit).mean()),
        "Always LLM semantic": float((judged["llm_rating"] == 2).mean()),
        "Always RAG semantic": float((judged["rag_rating"] == 2).mean()),
        "Always LLM lenient": float((judged["llm_rating"] >= 1).mean()),
        "Always RAG lenient": float((judged["rag_rating"] >= 1).mean()),
    }


def policy_judgments(judged: pd.DataFrame, decisions: np.ndarray) -> dict[str, float | int | None]:
    """Semantic / lenient accuracy of Always RAG and the policy on all, skipped and invoked sampled questions."""
    use = np.asarray(decisions, bool)
    out: dict[str, float | int | None] = {"n_skip": int((~use).sum()), "n_invoke": int(use.sum())}
    levels = {"semantic": lambda r: (r == 2).to_numpy(), "lenient": lambda r: (r >= 1).to_numpy()}
    subsets = {"all": np.ones(len(use), bool), "skipped": ~use, "invoked": use}
    for name, level in levels.items():
        llm, rag = level(judged["llm_rating"]), level(judged["rag_rating"])
        served = np.where(use, rag, llm)
        for sub, mask in subsets.items():
            out[f"{name} {sub} Always RAG"] = float(rag[mask].mean()) if mask.any() else None
            out[f"{name} {sub} BeneRAG"] = float(served[mask].mean()) if mask.any() else None
    return out


def seed_mean(per_seed: Mapping[int, Mapping[str, float | int | None]]) -> dict[str, float]:
    """Mean over seeds of every policy quantity (missing values skipped)."""
    keys = next(iter(per_seed.values())).keys()
    return {k: float(np.mean([v[k] for v in per_seed.values() if v[k] is not None])) for k in keys}
