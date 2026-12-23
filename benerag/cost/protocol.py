"""Execution-benchmark protocol of Table 16, fixed before measurement (Appendix G.5): questions and operating points.

Questions. The SQuAD questions that are in the canonical test split and in the shared-corpus test split, in source
order and de-duplicated, are permuted with ``default_rng(42)``; the first 500 are measured and the next 20 are the
warm-up set. A validation pool (shared-corpus and canonical validation questions, sorted by qid, permuted with
``default_rng(42)``; 50 measured, 20 warm-up) serves smoke tests only.

Operating points. BeneRAG and Q-B keep their canonical source-trained routers; each threshold is the rule of
Appendix C.2 on the canonical validation scores (first maximizer of U_call = F1 - 0.1 RR over 0.02..0.94).
Adaptive-RAG and SKR keep their own selected checkpoints and thresholds; SeaKR keeps delta -6 at the middle hidden
layer. ``PROTOCOL`` is the written protocol stored with the benchmark inputs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.io import sha256_file
from benerag.metrics import UTILITY_ALPHA
from benerag.policy import rounded_threshold

N_MEASURED = 500
N_WARMUP = 20
N_VALIDATION_MEASURED = 50
SELECTION_SEED = 42

PROTOCOL = {
    "status": "fixed before any measurement on the evaluation questions",
    "questions": "500 SQuAD shared-corpus test questions (seeded permutation, fixed order) after a separate "
                 "20-question warm-up run through every method of the repetition",
    "hardware": "one GPU, single-stream execution (batch size 1, query concurrency 1); device, driver and library "
                "details recorded in each run's settings.json",
    "generator": "Qwen/Qwen3.5-9B, float16, loaded once per process; chat template with thinking disabled; explicit "
                 "decoding (top-k 20 on sampled calls, repetition penalty 1.05, end-of-sequence <|im_end|> and "
                 "<|endoftext|>)",
    "answer_branches": {
        "no_retrieval": "K=3 samples (T 0.8, top-p 0.95, max 64 new tokens) in one call with three returned "
                        "sequences, seed 1000 + question index, normalized majority answer",
        # Appendix G.5: the 768-token context budget is packed with the Qwen2.5 tokenizer.
        "retrieval": "BM25 top-3 passages of the shared corpus packed to 768 Qwen2.5 tokens, canonical RAG prompt, "
                     "greedy, max 64 new tokens",
        "BeneRAG": "returns its own K=3 majority answer when skipping; confidence = greedy, max 8 new tokens, on "
                   "sample 1",
        "BeneRAG sequential": "three single-sample calls, seeded once before the first",
    },
    "methods": ["always_llm", "always_rag", "qb", "benerag_par", "benerag_seq", "adaptive_rag", "skr", "seakr",
                "rowen", "selfrag (separate pass, own generator)"],
    "method_order": "per question, the method list rotated to start at position (question index mod M)",
    "timing": "per (question, method): torch.cuda.synchronize, time.perf_counter, the full pipeline from question "
              "string to answer string, torch.cuda.synchronize, time.perf_counter; scoring outside the timed span",
    "caches": "models and the BM25 index loaded once; no answer, retrieval or prefix reuse across questions or "
              "methods",
    "failures": "retried once; persistent failures stay in the denominator with F1 0",
    "repetitions": "repetition 1 runs all nine Qwen-based methods, repetitions 2 and 3 the seven methods other than "
                   "SeaKR and Rowen-CL, then the Self-RAG pass; tables use repetition 1, repetitions 1-3 give the "
                   "latency ranges",
    "tokens": "per call input = prompt tokens x returned sequences, output = generated tokens up to and including "
              "the end-of-sequence token; C_tok = sum over calls of 0.25 x input + output; router encoder tokens "
              "recorded separately",
    "analysis": "F1 / EM from the executed answers; paired question bootstrap (B 10,000, seed 42) of parallel "
                "BeneRAG minus each other method for F1, latency and C_tok on repetition 1",
}


def permuted_split(frame: pd.DataFrame, n_measured: int, n_warmup: int,
                   seed: int = SELECTION_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measured and warm-up rows: the first ``n_measured`` and the next ``n_warmup`` of a seeded permutation."""
    order = np.random.default_rng(seed).permutation(len(frame))
    measured = frame.iloc[order[:n_measured]].reset_index(drop=True)
    warmup = frame.iloc[order[n_measured:n_measured + n_warmup]].reset_index(drop=True)
    return measured, warmup


def select_test_questions(source: pd.DataFrame, canonical_test: Collection[str], shared_test: Collection[str],
                          n_measured: int = N_MEASURED, n_warmup: int = N_WARMUP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark questions from the source rows (``qid``, ``question``, ``gold_answers``, in source order).

    The 500 measured questions are a subset of the 4,418-question SQuAD shared-corpus test set (Appendix G.5).
    """
    valid = set(canonical_test) & set(shared_test)
    frame = source[source["qid"].isin(valid)].drop_duplicates("qid").reset_index(drop=True)
    if len(frame) < n_measured + n_warmup:
        raise ValueError(f"need {n_measured + n_warmup} questions, found {len(frame)}")
    return permuted_split(frame, n_measured, n_warmup)


def select_validation_questions(source: pd.DataFrame, canonical_val: Collection[str], shared_val: Collection[str],
                                n_measured: int = N_VALIDATION_MEASURED,
                                n_warmup: int = N_WARMUP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smoke-test questions: shared-corpus validation questions sorted by qid, then permuted."""
    indexed = source.drop_duplicates("qid").set_index("qid")
    frame = indexed.loc[sorted(set(canonical_val) & set(shared_val))].reset_index()
    return permuted_split(frame, n_measured, n_warmup)


def checkpoint_sha256(path: str | Path) -> str:
    """SHA-256 of a checkpoint file, or of a ``save_pretrained`` directory (sorted 'relative-path sha256' lines)."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    lines = [f"{f.relative_to(path).as_posix()} {sha256_file(f)}" for f in sorted(path.rglob("*")) if f.is_file()]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def paper_threshold(val_scores: np.ndarray, llm_f1: np.ndarray, rag_f1: np.ndarray) -> dict[str, float]:
    """Threshold of Appendix C.2 (rounded to two decimals) with its validation F1, RR and U_call."""
    tau = rounded_threshold(val_scores, llm_f1, rag_f1)
    use = np.asarray(val_scores, dtype=float) > tau
    f1 = float(np.where(use, rag_f1, llm_f1).mean())
    rr = float(use.mean())
    return {"tau": tau, "val_F1": f1, "val_RR": rr, "val_U_call": f1 - UTILITY_ALPHA * rr}
