"""Natural Questions dev/validation split (7,830 examples) for the dataset transfer of Appendix H.7 and Table 2.

Eligibility follows Appendix H.7 (the NQ-open rule) and reads annotations only: an example is eligible when some
annotator short-answer span has 1-5 non-HTML tokens (3,610 of 7,830); yes/no-only and no-short-answer examples are
excluded. Gold answers are the distinct eligible spans in annotation order. Page text and answer spans are rendered
from the non-HTML tokens, glued where the page bytes are adjacent and otherwise separated by one space; the page gets
blank lines at HTML block boundaries so that the canonical chunker sees paragraphs. The shards are read from the
pinned Hub commit (``benerag.data.raw_sources.download_nq``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from benerag.data.transfer_sets import document_sha256, question_table, sample_order, unique_answers
from benerag.io import sha256_file

REPO_ID = "google-research-datasets/natural_questions"
REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
SHARDS = {
    "dev/validation-00000-of-00007.parquet": "348fb27f787e68e1c6389d0fdc3453a41fc66321ec30a2f3c451f1ef82d07c20",
    "dev/validation-00001-of-00007.parquet": "5be65bc20b859c5ca6041043507fbc8f34224192a70e5e767dcb2876f04468a4",
    "dev/validation-00002-of-00007.parquet": "d639409b817ceceacf3b2538fed27065ff296793c158707e9e07f3ab2f737a9d",
    "dev/validation-00003-of-00007.parquet": "4d1df3bea63e9bb567bdf3b87e8955b947f8c6f998bded0840c01bb9a13968bc",
    "dev/validation-00004-of-00007.parquet": "40781760176ff93afc84fb5dba1239f46a082aa2edc0e7dd4fad1a34f38435e0",
    "dev/validation-00005-of-00007.parquet": "3988c0d16f6b014348be130ef20ce324cf2b9bbafbddee96ad78a37e52e8903f",
    "dev/validation-00006-of-00007.parquet": "b3153de2b44df02e0f0a5eac8d82499ef175f99026e8e4dc30e55f4e3b22e725",
}
MAX_ANSWER_TOKENS = 5
BLOCK_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "dl"})
_TAG = re.compile(r"</?\s*([A-Za-z0-9]+)")
_PAGE_COLUMNS = [
    "id",
    "question.text",
    "document.title",
    "document.tokens.token",
    "document.tokens.is_html",
    "document.tokens.start_byte",
    "document.tokens.end_byte",
    "annotations.short_answers",
]


def shard_paths(snapshot_dir: str | Path) -> list[Path]:
    """The seven validation shards of a local snapshot, in shard order."""
    return [Path(snapshot_dir) / name for name in SHARDS]


def verify_shards(snapshot_dir: str | Path) -> None:
    """Raise if a shard is missing or its SHA-256 differs from the pinned Hub commit."""
    for name, expected in SHARDS.items():
        path = Path(snapshot_dir) / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"{path}: missing or sha256 differs from the pinned Hub commit")


def _is_block_boundary(token: str, blocks: frozenset | None) -> bool:
    match = _TAG.match(token)
    return blocks is not None and match is not None and match.group(1).lower() in blocks


def plain_text(
    tokens: Sequence[str],
    is_html: Sequence[bool],
    starts: Sequence[int] | None = None,
    ends: Sequence[int] | None = None,
    blocks: frozenset | None = None,
    lo: int = 0,
    hi: int | None = None,
) -> str:
    """Non-HTML tokens of ``tokens[lo:hi]`` as text.

    With byte offsets a token is glued to the previous text token when every token in between is byte-adjacent; with
    ``blocks`` the text is split into blank-line separated paragraphs at those HTML tags.
    """
    hi = len(tokens) if hi is None else hi
    paragraphs: list[str] = []
    current: list[str] = []
    glue, last = False, None
    for i in range(lo, hi):
        if starts is not None:
            if ends is None:
                raise ValueError("token start offsets require end offsets")
            if last is not None and starts[i] != last:
                glue = False
            last = ends[i]
        if is_html[i]:
            if _is_block_boundary(tokens[i], blocks):
                glue = False
                if current:
                    paragraphs.append(" ".join(current))
                    current = []
            continue
        if glue and current:
            current[-1] += tokens[i]
        else:
            current.append(tokens[i])
        glue = starts is not None
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs) if blocks is not None else " ".join(paragraphs)


def answer_spans(short_answers: Sequence[dict] | None, is_html: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, end, non-HTML token count) of every annotator short-answer span."""
    return [
        (int(s), int(e), int(e - s - int(is_html[s:e].sum())))
        for ann in short_answers or []
        for s, e in zip(ann["start_token"], ann["end_token"], strict=True)
    ]


def is_eligible(short_answers: Sequence[dict] | None, is_html: np.ndarray) -> bool:
    """NQ-open rule of Appendix H.7: some annotator short-answer span has 1-5 non-HTML tokens (yes/no-only and
    no-short-answer examples have no such span)."""
    return any(1 <= n <= MAX_ANSWER_TOKENS for _, _, n in answer_spans(short_answers, is_html))


def population(paths: Sequence[Path]) -> tuple[list[int], dict[str, int]]:
    """Global indices of eligible examples (shard order) and the counts of all and of eligible examples."""
    import pyarrow.parquet as pq

    eligible: list[int] = []
    total = 0
    for path in paths:
        table = pq.read_table(path, columns=["annotations.short_answers", "document.tokens.is_html"], use_threads=False)
        short, html = table.column("short_answers"), table.column("is_html")
        for r in range(table.num_rows):
            if is_eligible(short[r].as_py(), html[r].values.to_numpy(zero_copy_only=False)):
                eligible.append(total)
            total += 1
    return eligible, {"total": total, "eligible": len(eligible)}


def page_record(page: dict, index: int) -> dict:
    """Question record of one NQ page (``page`` holds the columns of ``_PAGE_COLUMNS`` as Python values)."""
    tokens, html, starts, ends = page["token"], page["is_html"], page["start_byte"], page["end_byte"]
    answers = []
    for ann in page["short_answers"] or []:
        for s, e in zip(ann["start_token"], ann["end_token"], strict=True):
            if 1 <= sum(1 for i in range(s, e) if not html[i]) <= MAX_ANSWER_TOKENS:
                answers.append(plain_text(tokens, html, starts, ends, lo=s, hi=e))
    document = plain_text(tokens, html, starts, ends, BLOCK_TAGS)
    return {
        "qid": "nq_" + str(page["id"]),
        "dataset": "natural_questions",
        "question": page["text"],
        "gold_answers": json.dumps(unique_answers(answers)),
        "source_document": document,
        "document_sha256": document_sha256(document),
        "evidence_field": "document",
        "evidence_title": page["title"],
        "evidence_pages": 1,
        "source_index": int(index),
        "source_split": "validation",
    }


def page_records(paths: Sequence[Path], order: Sequence[int]) -> list[dict]:
    """Question records for the global indices in ``order``, returned in that order."""
    import pyarrow.parquet as pq

    wanted, base, records = set(order), 0, {}
    for path in paths:
        n_rows = pq.ParquetFile(path).metadata.num_rows
        local = sorted(i - base for i in wanted if base <= i < base + n_rows)
        if local:
            table = pq.read_table(path, columns=_PAGE_COLUMNS, use_threads=False).take(local)
            names = ["id", "text", "title", "token", "is_html", "start_byte", "end_byte", "short_answers"]
            for k, li in enumerate(local):
                page = {name: table.column(name)[k].as_py() for name in names}
                records[base + li] = page_record(page, base + li)
        base += n_rows
    return [records[i] for i in order]


def nq_questions(snapshot_dir: str | Path):
    """All 3,610 eligible questions in seed-42 permuted order, and the population counts."""
    paths = shard_paths(snapshot_dir)
    eligible, counts = population(paths)
    order = [eligible[int(i)] for i in sample_order(len(eligible))]
    return question_table(page_records(paths, order)), counts
