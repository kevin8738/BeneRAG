"""Merged branch outputs of a branch generator on the canonical split (Appendix A.1; scoring of Appendix A.2).

The raw outputs are JSONL files per job and shard: ``llm`` rows hold the five sampled no-retrieval answers
(``samples``), ``conf`` rows the parsed verbalized confidence (``self_confidence_score``), ``rag`` rows the greedy
retrieval answer (``answer``). The merged table has one row per canonical-split question in corpus order
(``MERGED_OUTPUT_COLUMNS``): the question, dataset and reference aliases of the source corpus, the five samples as a
JSON list, the no-retrieval answer a_0 (normalized majority of the first K = 3 samples; the majority of all five that
an ``llm`` row also stores is not used), the confidence, the retrieval answer, and the token F1 / EM of both answers
against the reference aliases. ``experiments/router/build_frame.py`` builds the router frame from it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.generation.records import settings_path
from benerag.io import iter_jsonl, read_json
from benerag.router.frame import K_SAMPLES
from benerag.text import exact_match, majority_answer, parse_gold_answers, token_f1

JOBS = ("llm", "conf", "rag")
RAW_SAMPLES = 5
QUESTION_COLUMNS = ["qid", "dataset", "question", "gold_answers"]
MERGED_OUTPUT_COLUMNS = [*QUESTION_COLUMNS, "llm_answers", "llm_final_answer", "llm_f1", "llm_em",
                         "self_confidence_score", "rag_answer", "rag_f1", "rag_em"]


def raw_files(raw_dir: str | Path, job: str) -> list[Path]:
    """Raw output files of one job (``[<prefix>]<job>_<shard>.jsonl``), sorted by name."""
    return sorted(p for p in Path(raw_dir).glob(f"*{job}_*.jsonl") if p.name.split("_")[-2] == job)


def _valid_llm(row: dict) -> bool:
    samples = row.get("samples")
    return isinstance(samples, list) and len(samples) == RAW_SAMPLES and all(isinstance(s, str) for s in samples)


def _valid_conf(row: dict) -> bool:
    value = row.get("self_confidence_score")
    return isinstance(value, int | float) and bool(np.isfinite(value))


def _valid_rag(row: dict) -> bool:
    return isinstance(row.get("answer"), str)


ROW_CHECKS: dict[str, Callable[[dict], bool]] = {"llm": _valid_llm, "conf": _valid_conf, "rag": _valid_rag}


def load_job(files: Iterable[Path], job: str, qids: set[str]) -> dict[str, dict]:
    """qid -> raw record of one job; raises on malformed rows, duplicates, missing or foreign qids."""
    rows: dict[str, dict] = {}
    duplicates = []
    for path in files:
        for row in iter_jsonl(path):
            qid = str(row["qid"])
            if qid in rows:
                duplicates.append(qid)
                continue
            if not ROW_CHECKS[job](row):
                raise ValueError(f"{path.name}: malformed {job} row for qid {qid}")
            rows[qid] = row
    missing, foreign = qids - rows.keys(), rows.keys() - qids
    if duplicates or missing or foreign:
        raise ValueError(f"{job}: {len(duplicates)} duplicate, {len(missing)} missing, {len(foreign)} foreign qids")
    return rows


def load_raw_branches(raw_dir: str | Path, qids: set[str]) -> dict[str, dict[str, dict]]:
    """Every job's raw records keyed by qid."""
    return {job: load_job(raw_files(raw_dir, job), job, qids) for job in JOBS}


def check_generation_settings(raw_dir: str | Path, expected: Mapping[str, Mapping[str, object]],
                              eos_tokens: list[str], model: str, revision: str) -> list[str]:
    """Problems found in the per-shard ``generation_settings_<job>_<shard>.json`` files (empty list = consistent)."""
    problems = []
    for job, decoding in expected.items():
        for output in raw_files(raw_dir, job):
            path = settings_path(output)
            if not path.is_file():
                problems.append(f"{output.name}: missing {path.name}")
                continue
            settings = read_json(path)
            kwargs = settings.get("generate_kwargs", {})
            problems += [f"{path.name}: {k}={kwargs.get(k)!r}, expected {v!r}"
                         for k, v in decoding.items() if kwargs.get(k) != v]
            problems += [f"{path.name}: {field} differs" for field, value in
                         (("eos_tokens", eos_tokens), ("model", model), ("revision", revision), ("job", job))
                         if settings.get(field) != value]
    return problems


def _scores(answers: list[str], golds: list[list]) -> tuple[list[float], list[int]]:
    """Token F1 and EM of each answer against its reference aliases (Appendix A.2)."""
    return ([token_f1(a, g) for a, g in zip(answers, golds, strict=True)],
            [exact_match(a, g) for a, g in zip(answers, golds, strict=True)])


def merge_branch_outputs(questions: pd.DataFrame, raw: Mapping[str, Mapping[str, dict]],
                         k: int = K_SAMPLES) -> pd.DataFrame:
    """Merged branch-output table (``MERGED_OUTPUT_COLUMNS``) for the rows of ``questions``, in their order.

    ``questions`` holds ``QUESTION_COLUMNS`` of the canonical-split questions in corpus order.
    """
    out = questions[QUESTION_COLUMNS].reset_index(drop=True).copy()
    qids = out["qid"].tolist()
    samples = [raw["llm"][q]["samples"] for q in qids]
    finals = [majority_answer(s[:k]) for s in samples]
    rag = [raw["rag"][q]["answer"] for q in qids]
    golds = [parse_gold_answers(g) for g in out["gold_answers"]]
    out["llm_answers"] = [json.dumps(s, ensure_ascii=False) for s in samples]
    out["llm_final_answer"] = finals
    out["llm_f1"], out["llm_em"] = _scores(finals, golds)
    out["self_confidence_score"] = [raw["conf"][q]["self_confidence_score"] for q in qids]
    out["rag_answer"] = rag
    out["rag_f1"], out["rag_em"] = _scores(rag, golds)
    return out[MERGED_OUTPUT_COLUMNS]
