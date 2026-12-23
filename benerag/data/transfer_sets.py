"""Dataset-transfer question sets of Appendix H.7 and Table 2: TriviaQA (rc.wikipedia), Natural Questions, MuSiQue-Ans.

Every set is a question table with the columns in ``QUESTION_COLUMNS`` plus canonical 1:5 BM25 distractor contexts
built with a pool drawn from the set's own documents (``benerag.data.distractors``, Appendix B.1). The source document
is the first non-empty supplied Wikipedia page (TriviaQA), the reconstructed plain-text page (NQ) or every supplied
paragraph in file order (MuSiQue); neither answer presence nor supporting-paragraph flags select it. Questions are
drawn with ``default_rng(42).choice(population, n, replace=False)`` before any page or answer is inspected and are
kept in draw order; ``n = population`` gives a full seed-42 permutation. The 2,000-question TriviaQA development subset
of Appendix H.7 is the same call with ``n = 2000`` on the 7,993 validation questions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from benerag.data.distractors import dataset_contexts

SAMPLE_SEED = 42
QUESTION_COLUMNS = [
    "qid",
    "dataset",
    "question",
    "gold_answers",
    "source_document",
    "document_sha256",
    "evidence_field",
    "evidence_title",
    "evidence_pages",
    "source_index",
    "source_split",
]
TRIVIAQA_CONFIG = ("trivia_qa", "rc.wikipedia")
TRIVIAQA_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
TRIVIAQA_SPLIT = "validation"
TRIVIAQA_FIELDS = ("entity_pages", "search_results")
MUSIQUE = {
    "source": "official MuSiQue v1.0 data archive (github.com/StonyBrookNLP/musique, download_data.sh)",
    "url": "https://drive.usercontent.google.com/download?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
    "&export=download&confirm=t",
    "archive": "musique_v1.0.zip",
    "member": "data/musique_ans_v1.0_dev.jsonl",
    "file": "musique_ans_v1.0_dev.jsonl",
    "sha256": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}


def sample_order(population: int, n: int | None = None, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Seed-42 draw without replacement of ``n`` indices (all of them, permuted, when ``n`` is None)."""
    return np.random.default_rng(seed).choice(population, population if n is None else n, replace=False)


def document_sha256(document: str) -> str:
    """SHA-256 of the UTF-8 document text (the document identity stored with every transfer question)."""
    return hashlib.sha256(document.encode()).hexdigest()


def unique_answers(answers: Iterable[object]) -> list:
    """Answers de-duplicated in first-occurrence order."""
    return list(dict.fromkeys(answers))


def question_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Question table with the shared column order; qids must be unique."""
    table = pd.DataFrame(list(rows), columns=pd.Index(QUESTION_COLUMNS))
    if not table["qid"].is_unique:
        raise ValueError("duplicate qids in a transfer question set")
    return table


def set_contexts(questions: pd.DataFrame, workers: int = 1) -> list[dict]:
    """Canonical distractor contexts for a question set, pool drawn from the set's own documents."""
    return list(dataset_contexts(questions[["qid", "question", "source_document"]], workers=workers))


# ----------------------------------------------------------------------------------------------------- TriviaQA
def load_triviaqa(cache_dir: str | Path | None = None):
    """The TriviaQA rc.wikipedia validation split at the pinned Hub commit (Hugging Face ``datasets``)."""
    from datasets import load_dataset

    data = load_dataset(
        *TRIVIAQA_CONFIG, revision=TRIVIAQA_REVISION, cache_dir=None if cache_dir is None else str(cache_dir)
    )
    return data[TRIVIAQA_SPLIT]


def triviaqa_evidence(row: Mapping) -> list[tuple[str, str, str]]:
    """(field, title, page text) of every non-empty supplied Wikipedia page, entity pages first."""
    evidence = []
    for field in TRIVIAQA_FIELDS:
        pages = row.get(field, {})
        titles = pages.get("title", pages.get("filename", []))
        for j, text in enumerate(pages.get("wiki_context", [])):
            if str(text).strip():
                evidence.append((field, titles[j] if j < len(titles) else str(j), text))
    return evidence


def triviaqa_record(row: Mapping, index: int, split: str = TRIVIAQA_SPLIT) -> dict:
    """Question record of one TriviaQA example; the document is the first supplied page (no answer-guided choice)."""
    evidence = triviaqa_evidence(row)
    if not evidence:
        raise ValueError(f"no Wikipedia evidence for {row['question_id']}")
    field, title, document = evidence[0]
    answers = unique_answers([row["answer"]["value"]] + list(row["answer"].get("aliases", [])))
    return {
        "qid": "triviaqa_" + row["question_id"],
        "dataset": "trivia_qa",
        "question": row["question"],
        "gold_answers": json.dumps(answers),
        "source_document": document,
        "document_sha256": document_sha256(document),
        "evidence_field": field,
        "evidence_title": title,
        "evidence_pages": len(evidence),
        "source_index": int(index),
        "source_split": split,
    }


def triviaqa_questions(data, n: int | None = None) -> pd.DataFrame:
    """Seed-42 TriviaQA question set (``n`` None = all 7,993 validation questions in permuted order)."""
    order = sample_order(len(data), n)
    return question_table([triviaqa_record(data[int(i)], int(i)) for i in order])


# ----------------------------------------------------------------------------------------------------- MuSiQue
def musique_examples(path: str | Path) -> list[dict]:
    """MuSiQue-Ans dev examples in file order with their paragraphs sorted by ``idx``."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        {
            "id": r["id"],
            "question": r["question"],
            "index": i,
            "answers": unique_answers([r["answer"]] + list(r.get("answer_aliases") or [])),
            "paragraphs": [(p["title"], p["paragraph_text"]) for p in sorted(r["paragraphs"], key=lambda p: p["idx"])],
        }
        for i, r in enumerate(rows)
    ]


def render_paragraphs(paragraphs: Sequence[tuple[str, str]]) -> str:
    """Own document of a multi-hop question: every supplied paragraph as ``<title>: <text>``, blank-line separated."""
    return "\n\n".join(f"{title}: {text}" for title, text in paragraphs)


def musique_record(example: Mapping) -> dict:
    """Question record of one MuSiQue-Ans example."""
    document = render_paragraphs(example["paragraphs"])
    return {
        "qid": f"musique_{example['id']}",
        "dataset": "musique",
        "question": example["question"],
        "gold_answers": json.dumps(example["answers"], ensure_ascii=False),
        "source_document": document,
        "document_sha256": document_sha256(document),
        "evidence_field": "paragraphs",
        "evidence_title": " | ".join(t for t, _ in example["paragraphs"]),
        "evidence_pages": len(example["paragraphs"]),
        "source_index": example["index"],
        "source_split": "validation",
    }


def musique_questions(path: str | Path) -> pd.DataFrame:
    """All MuSiQue-Ans dev questions (2,417) in seed-42 permuted order."""
    examples = musique_examples(path)
    return question_table([musique_record(examples[int(i)]) for i in sample_order(len(examples))])
