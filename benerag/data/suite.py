"""Source-generator inputs and router frames of the dataset-transfer sets (Appendix H.7; Table 2; Table H.3).

The generator reads ``inputs.parquet`` (``qid``, ``question``, ``context``) in question-table order; rows are processed
in 2,500-row chunks with the source seeding rule of Appendix A.1. A suite frame is the router frame of the transfer
rows: an assembled CSV (first-three-sample majority answer, scored retrieval answer, confidence) goes through the
canonical frame builder. The frozen router and the source threshold are applied without target-side fitting, so
every row of a transfer set is an evaluation row (``split`` = ``test``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from benerag.router.frame import build_router_frame, read_merged_branch_outputs
from benerag.text import exact_match, token_f1

SUITE_CHUNK = 2500
SUITE_DATASETS = {"triviaqa": 7993, "nq": 3610, "musique": 2417}
EVALUATION_SPLIT = "test"


def suite_inputs(questions: pd.DataFrame, contexts: Mapping[str, str]) -> pd.DataFrame:
    """Generator inputs in question-table order."""
    if set(contexts) != set(questions["qid"]):
        raise ValueError("contexts do not cover the question set exactly")
    return pd.DataFrame(
        {
            "qid": questions["qid"].astype(str),
            "question": questions["question"].astype(str),
            "context": [contexts[q] for q in questions["qid"]],
        }
    )


def chunk_bounds(n_rows: int, chunk: int = SUITE_CHUNK) -> dict[int, tuple[int, int]]:
    """Row range [start, end) of every generation chunk."""
    return {ci: (ci * chunk, min((ci + 1) * chunk, n_rows)) for ci in range((n_rows + chunk - 1) // chunk)}


def assemble_suite_table(
    questions: pd.DataFrame, llm: Mapping[str, dict], conf: Mapping[str, dict], rag: Mapping[str, dict]
) -> pd.DataFrame:
    """Assembled branch table of a transfer set (the CSV the frame builder reads)."""
    qids = questions["qid"].tolist()
    golds = [json.loads(g) for g in questions["gold_answers"]]
    answers = [rag[q]["answer"] for q in qids]
    return pd.DataFrame(
        {
            "qid": qids,
            "dataset": questions["dataset"].tolist(),
            "question": questions["question"].tolist(),
            "llm_answers": [json.dumps(llm[q]["samples"], ensure_ascii=False) for q in qids],
            "gold_answers": [repr(g) for g in golds],
            "self_confidence_score": [conf[q]["self_confidence_score"] for q in qids],
            "rag_answer": answers,
            "rag_f1": [float(token_f1(a, g)) for a, g in zip(answers, golds, strict=True)],
            "rag_em": [float(exact_match(a, g)) for a, g in zip(answers, golds, strict=True)],
        }
    )


def build_suite_frame(assembled_csv: str | Path, questions: pd.DataFrame) -> pd.DataFrame:
    """Router frame (K = 3, epsilon = 0.05) built from the written assembled CSV, rows in question-table order."""
    qids = questions["qid"].tolist()
    frame = build_router_frame(read_merged_branch_outputs(assembled_csv), dict.fromkeys(qids, EVALUATION_SPLIT))
    if frame["qid"].tolist() != qids:
        raise ValueError("frame rows differ from the question set")
    return frame
