"""File I/O shared by all experiments (no paper object of its own): tables, JSON / JSONL, router score files, hashes.

Router score files hold the routing scores b(q) of Eq. (5) and follow the layout of
``experiments/router/train_router.py``: ``<stem>_val.csv`` and
``<stem>_test.csv`` with columns ``qid, score``. ``ScoreRegistry`` resolves a run stem to its files; a JSON score map
can point any stem to other files or columns (for example a score table with ``score_benefit`` /
``score_correctness`` columns)::

    {"fb_s42": {"val": "validation_scores.csv", "test": "test_scores.csv", "column": "score_benefit"}}

Relative paths in a score map are resolved against the directory of the map file.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benerag.paths import scores_dir


def _to_builtin(value: Any) -> Any:
    """JSON encoder fallback for numpy scalars and arrays and paths."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def dumps_json(obj: Any, indent: int | None = 2) -> str:
    """Serialize ``obj`` deterministically (sorted keys, UTF-8 text, numpy values as Python values)."""
    return json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False, default=_to_builtin)


def write_json(path: str | Path, obj: Any, indent: int | None = 2) -> Path:
    """Write ``obj`` as deterministic JSON with a trailing newline; parent directories are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_json(obj, indent) + "\n", encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield the records of a JSONL file, skipping blank lines."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[dict]:
    """All records of a JSONL file."""
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write records as JSONL (one compact object per line, keys in insertion order)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, default=_to_builtin) + "\n")
    return path


def read_table(path: str | Path, columns: Sequence[str] | None = None, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV or parquet file; ``qid`` is always read as a string."""
    path = Path(path)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=list(columns) if columns else None, **kwargs)
    else:
        frame = pd.read_csv(path, usecols=pd.Index(columns) if columns else None, dtype={"qid": str}, **kwargs)
    if "qid" in frame:
        frame["qid"] = frame["qid"].astype(str)
    return frame


def write_table(path: str | Path, frame: pd.DataFrame) -> Path:
    """Write a CSV or parquet file (no index column); parent directories are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)
    return path


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_scores(path: str | Path, qids: Sequence[str] | pd.Index | None = None, column: str = "score") -> np.ndarray:
    """Router scores from a CSV with ``qid`` and ``column``, aligned to ``qids`` when given (float64)."""
    table = pd.read_csv(path, usecols=pd.Index(["qid", column]), dtype={"qid": str})
    series = table.set_index("qid")[column]
    if not series.index.is_unique:
        raise ValueError(f"{path}: duplicate qids")
    if qids is None:
        return series.to_numpy(float)
    series = series.reindex(pd.Index([str(q) for q in qids]))
    if series.isna().any():
        raise ValueError(f"{path}: {int(series.isna().sum())} requested qids have no score in column {column!r}")
    return series.to_numpy(float)


def write_scores(path: str | Path, qids: Sequence[str] | pd.Series, scores: np.ndarray) -> Path:
    """Write a ``qid,score`` CSV in frame order (the score dtype is kept, so float32 scores keep their repr)."""
    table = pd.DataFrame({"qid": pd.Series(qids).astype(str).to_numpy(), "score": scores})
    return write_table(path, table)


@dataclass(frozen=True)
class ScoreSource:
    """Validation and test score files of one router run, the column that holds the score and a display name."""

    val: Path | None
    test: Path | None
    column: str = "score"
    name: str = ""

    @classmethod
    def from_stem(cls, stem: str | Path, column: str = "score", name: str = "") -> ScoreSource:
        """Score pair ``<stem>_val.csv`` / ``<stem>_test.csv``."""
        return cls(Path(f"{stem}_val.csv"), Path(f"{stem}_test.csv"), column, name)

    @classmethod
    def parse(cls, text: str) -> ScoreSource:
        """``NAME=STEM`` or ``NAME=STEM@COLUMN`` (score pair ``STEM_val.csv`` / ``STEM_test.csv``)."""
        name, _, rest = text.partition("=")
        if not name or not rest:
            raise ValueError(f"expected NAME=STEM[@COLUMN], got {text!r}")
        stem, _, column = rest.partition("@")
        return cls.from_stem(stem, column or "score", name)

    def path(self, split: str) -> Path | None:
        """Score file of a split (``val`` or ``test``)."""
        return {"val": self.val, "test": self.test}[split]

    def load(self, split: str, qids: Sequence[str] | pd.Series) -> np.ndarray:
        """Scores of ``qids`` on one split (aligned, float64)."""
        path = self.path(split)
        if path is None:
            raise FileNotFoundError(f"{self.name or 'router'}: no {split} score file registered")
        return read_scores(path, list(qids), self.column)


class ScoreRegistry:
    """Resolves a run stem to its score files: explicit map entries first, then ``<root>/<stem>_<split>.csv``."""

    def __init__(self, root: str | Path | None = None, overrides: Mapping[str, ScoreSource] | None = None):
        self.root = Path(root) if root is not None else scores_dir()
        self.overrides = dict(overrides or {})

    @classmethod
    def from_map(cls, map_path: str | Path | None, root: str | Path | None = None) -> ScoreRegistry:
        """Registry with the entries of a JSON score map (or none)."""
        if not map_path:
            return cls(root)
        base = Path(map_path).parent

        def resolve(path: str | None) -> Path | None:
            return None if path is None else (Path(path) if Path(path).is_absolute() else base / path)

        entries = {
            stem: ScoreSource(resolve(spec.get("val")), resolve(spec.get("test")), spec.get("column", "score"))
            for stem, spec in read_json(map_path).items()
        }
        return cls(root, entries)

    def source(self, stem: str) -> ScoreSource:
        """Score files of a run stem."""
        if stem in self.overrides:
            return self.overrides[stem]
        return ScoreSource.from_stem(self.root / stem)

    def scores(self, stem: str, split: str, qids: Sequence[str] | pd.Series) -> np.ndarray:
        """Scores of ``stem`` on ``split`` ('val' or 'test') aligned to ``qids``."""
        return self.source(stem).load(split, qids)


def expand_paths(patterns: Iterable[str | Path]) -> list[Path]:
    """Files matching each path or glob pattern (sorted within a pattern, patterns in the given order)."""
    paths: list[Path] = []
    for pattern in patterns:
        paths += [Path(match) for match in sorted(glob.glob(str(pattern)))]
    return paths


def iter_complete_records(path: str | Path) -> Iterator[dict]:
    """JSONL records of a file; blank lines and lines cut short by an interrupted writer are skipped."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_records(paths: Iterable[str | Path]) -> dict[str, dict]:
    """First complete JSONL record per qid across the files, in file order."""
    records: dict[str, dict] = {}
    for path in paths:
        for record in iter_complete_records(path):
            records.setdefault(str(record["qid"]), record)
    return records


def records_field(records: Mapping[str, dict], qids: Sequence[str], field: str) -> list:
    """Values of ``field`` for ``qids`` in order; raises when a qid has no record."""
    missing = [qid for qid in qids if qid not in records]
    if missing:
        raise KeyError(f"{len(missing)} qids have no record (e.g. {missing[:3]})")
    return [records[qid][field] for qid in qids]


def _ends_inside_a_line(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as stream:
        stream.seek(-1, os.SEEK_END)
        return stream.read(1) != b"\n"


def append_records(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Append JSONL records and flush them to disk (generation runs resume from what is on disk).

    A line left unfinished by an interrupted writer is closed first, so it stays a single unparsable line.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = "\n" if _ends_inside_a_line(path) else ""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(prefix)
        stream.write("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
        stream.flush()
        os.fsync(stream.fileno())


def read_branch_outputs(
    path: str | Path,
    qids: Sequence[str] | pd.Series | None = None,
    columns: Sequence[str] = ("qid", "gold_answers", "llm_answers", "rag_answer"),
) -> pd.DataFrame:
    """Columns of a merged branch-output CSV (empty cells kept as empty strings), restricted to and ordered by
    ``qids`` when given. ``llm_answers`` holds the JSON list of sampled no-retrieval answers."""
    table = pd.read_csv(path, usecols=pd.Index(columns), dtype={"qid": str}, keep_default_na=False)
    table = table.drop_duplicates("qid").set_index("qid")
    if qids is not None:
        missing = pd.Index(qids).difference(table.index)
        if len(missing):
            raise ValueError(f"{path}: {len(missing)} requested qids are missing")
        table = table.loc[list(qids)]
    return table.reset_index()
