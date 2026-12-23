"""Generator-transfer targets (Table 4; Appendix H.1): registry, router texts and branch outcomes.

Every target is evaluated on the 10,000 canonical test questions, in the order of the canonical split file. A
target's router text is the source serialization (question, three sampled no-retrieval answers, verbalized
confidence about the first sample; Appendix C.1) built from its own outputs, with the confidence read by the unified
parser of Appendix H.1. Its outcomes are the token F1 of the majority answer of the first three samples (no
retrieval) and of the greedy retrieval answer, against the same reference aliases as the source.

Each target stores three outputs per question: ``llm`` records (``samples``), ``conf`` records (``raw`` reply) and
``rag`` records (``answer``). Two layouts:
  observations   ``<target>_{llm,conf,rag}.jsonl`` in the observations directory (open-weight targets over the
                 target inputs, API targets); Claude Sonnet 4.5's confidence file is the re-queried reply.
  branches       the branch-job shards ``{llm,conf,rag}_<shard>.jsonl`` of a branch generator over the source inputs:
                 Qwen2.5-7B-Instruct, whose outputs on the canonical split are also the Appendix H.9 source data and
                 whose five native samples per test question enter Appendix I.1.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from benerag.data.branches import JOBS, raw_files
from benerag.generation.confidence import parse_unified
from benerag.io import read_jsonl, read_table
from benerag.router.frame import K_SAMPLES, read_split
from benerag.router.serialize import serialize_observation
from benerag.text import majority_answer, parse_gold_answers, token_f1

TARGET_FRAME_COLUMNS = ["qid", "dataset", "text", "llm_f1", "rag_f1"]
OutputFiles = dict[str, list[Path]]


@dataclass(frozen=True)
class TargetSpec:
    """One target generator: display label, output layout and (observations layout) the confidence file name."""

    name: str
    label: str
    layout: str
    confidence_file: str = ""

    def output_files(self, directory: str | Path) -> OutputFiles:
        """The no-retrieval, confidence and retrieval output files of the target in ``directory``."""
        return OUTPUT_LAYOUTS[self.layout](self, Path(directory))


def _observation_files(spec: TargetSpec, directory: Path) -> OutputFiles:
    conf = spec.confidence_file or f"{spec.name}_conf.jsonl"
    return {"llm": [directory / f"{spec.name}_llm.jsonl"], "conf": [directory / conf],
            "rag": [directory / f"{spec.name}_rag.jsonl"]}


def _branch_files(_: TargetSpec, directory: Path) -> OutputFiles:
    return {job: raw_files(directory, job) for job in JOBS}


OUTPUT_LAYOUTS: dict[str, Callable[[TargetSpec, Path], OutputFiles]] = {
    "observations": _observation_files,
    "branches": _branch_files,
}

SOURCE = "source"
SOURCE_LABEL = "Qwen3.5-9B (source)"
TARGETS: dict[str, TargetSpec] = {
    "qwen25": TargetSpec("qwen25", "Qwen2.5-7B", "branches"),
    "gpt41": TargetSpec("gpt41", "GPT-4.1", "observations"),
    "claude": TargetSpec("claude", "Claude Sonnet 4.5", "observations", "claude_conf_requery.jsonl"),
    "llama": TargetSpec("llama", "Llama-3.1-8B", "observations"),
    "phi": TargetSpec("phi", "Phi-3.5-mini", "observations"),
    "exaone": TargetSpec("exaone", "EXAONE-3.5-2.4B", "observations"),
}
LABELS = {SOURCE: SOURCE_LABEL, **{name: spec.label for name, spec in TARGETS.items()}}


def canonical_qids(split_path: str | Path, split: str = "test") -> list[str]:
    """qids of one split in the order of the canonical split file."""
    return [qid for qid, part in read_split(split_path).items() if part == split]


@dataclass(frozen=True)
class SourceQuestions:
    """Question text, reference aliases and dataset name of every source question, by qid."""

    question: Mapping[str, str]
    gold: Mapping[str, object]
    dataset: Mapping[str, str]

    @classmethod
    def from_branch_outputs(cls, path: str | Path) -> SourceQuestions:
        """Read them from the merged branch-output CSV of the source generator."""
        table = pd.read_csv(path, keep_default_na=False, dtype={"qid": str},
                            usecols=["qid", "dataset", "question", "gold_answers"]).drop_duplicates("qid")
        return cls(dict(zip(table["qid"], table["question"], strict=True)),
                   dict(zip(table["qid"], table["gold_answers"], strict=True)),
                   dict(zip(table["qid"], table["dataset"], strict=True)))


def read_records(paths: Sequence[str | Path]) -> dict[str, dict]:
    """JSONL records keyed by qid (as a string) over one or more files; the last record of a qid wins."""
    return {str(record["qid"]): record for path in paths for record in read_jsonl(path)}


def observation_row(qid: str, questions: SourceQuestions, llm: Mapping, conf: Mapping, rag: Mapping) -> dict:
    """One target row from its outputs: router text with the unified-parser confidence (Appendix H.1) and the token
    F1 of both branches."""
    samples = list(llm["samples"])[:K_SAMPLES]
    gold = parse_gold_answers(questions.gold[qid])
    return {"qid": qid, "dataset": questions.dataset[qid],
            "text": serialize_observation(questions.question[qid], samples, parse_unified(conf["raw"]).value),
            "llm_f1": float(token_f1(majority_answer(samples), gold)), "rag_f1": float(token_f1(rag["answer"], gold))}


def observation_frame(qids: Sequence[str], questions: SourceQuestions,
                      files: Mapping[str, Sequence[str | Path]]) -> pd.DataFrame:
    """Target frame over ``qids`` from the llm / conf / rag output files (every qid must have all three outputs)."""
    records = {job: read_records(paths) for job, paths in files.items()}
    missing = {job: sum(q not in recs for q in qids) for job, recs in records.items()}
    if any(missing.values()):
        raise ValueError(f"target outputs miss canonical qids: {missing}")
    rows = [observation_row(q, questions, records["llm"][q], records["conf"][q], records["rag"][q]) for q in qids]
    return pd.DataFrame(rows, columns=TARGET_FRAME_COLUMNS)


def source_frame(frame_path: str | Path, qids: Sequence[str], split: str = "test") -> pd.DataFrame:
    """The source generator's own rows of the canonical router frame, in the order of ``qids``."""
    frame = read_table(frame_path, columns=["qid", "split", *TARGET_FRAME_COLUMNS[1:]])
    frame = frame[frame["split"] == split].set_index("qid").reindex(list(qids)).reset_index()
    if frame["text"].isna().any():
        raise ValueError(f"{frame_path}: frame misses {int(frame['text'].isna().sum())} qids")
    return frame[TARGET_FRAME_COLUMNS]


def build_target_frame(spec: TargetSpec, qids: Sequence[str], questions: SourceQuestions,
                       directories: Mapping[str, str | Path]) -> pd.DataFrame:
    """Target frame of a registered target; ``directories`` maps each output layout to the directory that holds it."""
    return observation_frame(qids, questions, spec.output_files(directories[spec.layout]))
