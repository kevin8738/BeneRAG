"""Integrity audit of the raw branch outputs of a branch generator (Appendix A.1).

Coverage of the canonical split per job (rows per file, duplicates, missing and foreign qids) and the confidence
parse of Appendix A.1: replies whose first token is not a number in [0, 1] (they fall back to 0.5), overall and on the
test questions (every canonical test question has a valid confidence response), and whether every recorded value
equals the first-token parse (or 0.5).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from benerag.data.branches import JOBS, raw_files
from benerag.generation.confidence import FALLBACK, first_token_value
from benerag.io import iter_jsonl, sha256_file


def job_rows(raw_dir: str | Path, job: str, split_qids: set[str]) -> tuple[dict[str, dict], dict]:
    """First record per qid of one job and the file / coverage summary."""
    rows: dict[str, dict] = {}
    per_file, duplicates, lines = {}, 0, 0
    for path in raw_files(raw_dir, job):
        n = 0
        for record in iter_jsonl(path):
            qid = str(record["qid"])
            lines += 1
            n += 1
            if qid in rows:
                duplicates += 1
                continue
            rows[qid] = record
        per_file[path.name] = {"rows": n, "sha256": sha256_file(path)}
    return rows, {
        "files": per_file,
        "total_lines": lines,
        "unique_qids": len(rows),
        "duplicate_lines": duplicates,
        "missing": len(split_qids - rows.keys()),
        "foreign": len(rows.keys() - split_qids),
    }


def conf_summary(conf: Mapping[str, dict], split: Mapping[str, str]) -> dict:
    """First-token parse failures (overall and on test) and recorded-value consistency."""
    parsed = {q: first_token_value(r["raw"]) for q, r in conf.items()}
    failed = [q for q, v in parsed.items() if v is None]
    stored_ok = sum(
        (FALLBACK if parsed[q] is None else parsed[q]) == r["self_confidence_score"] for q, r in conf.items()
    )
    return {
        "n": len(conf),
        "strict_parse_fail": len(failed),
        "strict_fail_test": sum(split.get(q) == "test" for q in failed),
        "test_n": sum(split.get(q) == "test" for q in conf),
        "stored_equals_strict_or_0.5": stored_ok,
    }


def raw_integrity(raw_dir: str | Path, split: Mapping[str, str]) -> dict:
    """The full audit report."""
    split_qids = set(split)
    report: dict = {"split_rows": len(split), "split_counts": dict(Counter(split.values())), "jobs": {}}
    rows = {}
    for job in JOBS:
        rows[job], report["jobs"][job] = job_rows(raw_dir, job, split_qids)
    report["conf"] = conf_summary(rows["conf"], split)
    return report
