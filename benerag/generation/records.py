"""Output records of the generation jobs and the answer aggregation of Appendix A.1.

``llm`` records hold the stripped samples and their normalized majority (``answer``, over all drawn samples); the
router and the branch outcome always use the majority of the first K = 3 samples. ``conf`` records hold the stripped
reply (``raw``) and, for the branch generators, its first-token value; ``rag`` records hold the stripped answer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from benerag.generation.confidence import parse_first_token
from benerag.io import dumps_json, iter_jsonl, read_json, write_json
from benerag.router.frame import K_SAMPLES
from benerag.text import majority_answer


def final_answer(samples: Sequence[str], k: int = K_SAMPLES) -> str:
    """Normalized majority answer a_0 of the first ``k`` samples (Appendix A.1; ties to the earliest sample)."""
    return majority_answer(list(samples)[:k])


def split_samples(texts: Sequence[str], n_rows: int, k: int) -> list[list[str]]:
    """Group ``n_rows * k`` decoded sequences into stripped per-row sample lists (row-major, as ``generate`` returns)."""
    return [[t.strip() for t in texts[i * k : (i + 1) * k]] for i in range(n_rows)]


def llm_record(qid: str, samples: list[str]) -> dict:
    """No-retrieval record: majority over all samples and the samples."""
    return {"qid": qid, "answer": majority_answer(samples), "samples": samples}


def conf_record(qid: str, text: str, parse: Callable[[object], float] | None = parse_first_token) -> dict:
    """Confidence record: stripped reply and, when a parser is given, its value (parsed from the unstripped text)."""
    record = {"qid": qid, "raw": text.strip()}
    if parse is not None:
        record["self_confidence_score"] = parse(text)
    return record


def rag_record(qid: str, text: str) -> dict:
    """Retrieval record: stripped answer."""
    return {"qid": qid, "answer": text.strip()}


def job_records(
    job: str,
    qids: Sequence[str],
    texts: Sequence[str],
    k: int,
    parse: Callable[[object], float] | None = parse_first_token,
) -> list[dict]:
    """Records of one generated batch (``texts`` from ``generate``: ``k`` sequences per row for ``llm``)."""
    if job == "llm":
        return [llm_record(q, s) for q, s in zip(qids, split_samples(texts, len(qids), k), strict=True)]
    if job == "conf":
        return [conf_record(q, t, parse) for q, t in zip(qids, texts, strict=True)]
    return [rag_record(q, t) for q, t in zip(qids, texts, strict=True)]


def require_first_samples(qids: Iterable[str], samples: Mapping[str, object]) -> None:
    """Check the whole job before saving settings or sending a confidence request."""
    for qid in qids:
        if samples.get(qid) is None:
            raise ValueError(f"missing first sample for {qid}. Finish the llm job first.")


def settings_path(output: Path) -> Path:
    """Settings file paired with one generator output."""
    return output.with_name(f"generation_settings_{output.stem}.json")


def bind_generation(output: Path, settings: dict, inputs: Iterable[tuple]) -> None:
    """Bind the output to the ordered questions and context/first sample, before any resume or request."""
    digest = hashlib.sha256()
    seen = set()
    for row in inputs:
        if row[0] in seen:
            raise ValueError(f"duplicate input qid {row[0]}")
        seen.add(row[0])
        digest.update((dumps_json(row, indent=None) + "\n").encode())
    run = {**settings, "inputs_sha256": digest.hexdigest()}
    path = settings_path(output)
    if output.exists():
        if not path.exists() or read_json(path) != run:
            raise ValueError(
                f"Cannot resume {output}: missing or different generation settings or inputs. Use a new --out."
            )
    else:
        write_json(path, run)


def completed_qids(path: Path, expected: set[str]) -> set[str]:
    """Only reuse unambiguous records that belong to the requested inputs."""
    done = set()
    if path.exists():
        for record in iter_jsonl(path):
            qid = str(record["qid"])
            if qid not in expected:
                raise ValueError(f"Cannot resume {path}: foreign qid {qid}. Use a new --out.")
            if qid in done:
                raise ValueError(f"Cannot resume {path}: duplicate qid {qid}")
            done.add(qid)
    return done
