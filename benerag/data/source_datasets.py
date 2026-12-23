"""Source datasets of Section 4.1 and Appendix A.3: the 229,021-question source corpus and the HotpotQA supporting titles.

SQuAD v1.1 (train + validation, 98,169), HotpotQA distractor (train + validation, 97,852) and AdversarialQA (the
dbidaf, dbert and droberta configurations, train + validation each, 33,000), each read from its pinned Hub commit.
``gold_answers`` is the Python repr of the answer list (SQuAD / AdversarialQA: every annotated answer text,
duplicates kept; HotpotQA: the single answer). A HotpotQA source document is every supplied paragraph, including the
supporting ones (Appendix B.1), as ``<title>: <sentences>`` separated by blank lines, where the sentences are printed
as a NumPy object array with numpy's default print options. The supporting titles of a HotpotQA question (the
partial-evidence condition of Appendix H.4) are the distinct titles of its supporting facts, sorted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

SOURCE_COLUMNS = ("qid", "dataset", "question", "gold_answers", "source_document")
SPLITS = ("train", "validation")


def squad_record(example: dict, config: str) -> dict:
    """SQuAD v1.1 question record."""
    return {
        "qid": example["id"],
        "dataset": "squad_v1",
        "question": example["question"],
        "gold_answers": repr(list(example["answers"]["text"])),
        "source_document": example["context"],
    }


def hotpot_document(context: dict) -> str:
    """All ten supplied HotpotQA paragraphs, ``<title>: <sentence array>``, blank-line separated."""
    return "\n\n".join(
        f"{title}: {np.array(sentences, dtype=object)}"
        for title, sentences in zip(context["title"], context["sentences"], strict=True)
    )


def hotpot_record(example: dict, config: str) -> dict:
    """HotpotQA (distractor setting) question record."""
    return {
        "qid": example["id"],
        "dataset": "hotpot_qa",
        "question": example["question"],
        "gold_answers": repr([example["answer"]]),
        "source_document": hotpot_document(example["context"]),
    }


def adversarial_record(example: dict, config: str) -> dict:
    """AdversarialQA question record; the qid carries the configuration name."""
    return {
        "qid": f"{config}_{example['id']}",
        "dataset": "adversarial_qa",
        "question": example["question"],
        "gold_answers": repr(list(example["answers"]["text"])),
        "source_document": example["context"],
    }


@dataclass(frozen=True)
class SourceDataset:
    """A Hugging Face dataset at a pinned Hub commit, its configurations in corpus order and the record builder."""

    name: str
    repo: str
    revision: str
    configs: tuple[str, ...]
    record: Callable[[dict, str], dict]


SQUAD = SourceDataset(
    "squad_v1", "rajpurkar/squad", "7b6d24c440a36b6815f21b70d25016731768db1f", ("plain_text",), squad_record
)
HOTPOT = SourceDataset(
    "hotpot_qa", "hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", ("distractor",), hotpot_record
)
ADVERSARIAL = SourceDataset(
    "adversarial_qa",
    "UCLNLP/adversarial_qa",
    "c2d5f738db1ad21a4126a144dfbb00cb51e0a4a9",
    ("dbidaf", "dbert", "droberta"),
    adversarial_record,
)
SOURCES = (SQUAD, HOTPOT, ADVERSARIAL)

Loader = Callable[[SourceDataset, str, str], Iterable[dict]]


def hf_loader(cache_dir: str | None = None) -> Loader:
    """Examples of (dataset, config, split) through ``datasets.load_dataset`` at the pinned Hub commit."""
    from datasets import load_dataset

    return lambda source, config, split: load_dataset(
        source.repo, config, split=split, revision=source.revision, cache_dir=cache_dir
    )


def source_records(loader: Loader, sources: Iterable[SourceDataset] = SOURCES) -> Iterator[dict]:
    """Records in corpus order: dataset by dataset, configuration by configuration, train before validation."""
    for source in sources:
        for config in source.configs:
            for split in SPLITS:
                for example in loader(source, config, split):
                    yield source.record(example, config)


def source_question_table(loader: Loader) -> pd.DataFrame:
    """The source question table (``SOURCE_COLUMNS``), 229,021 rows in corpus order."""
    return pd.DataFrame(list(source_records(loader)), columns=pd.Index(SOURCE_COLUMNS))


def supporting_titles(example: dict) -> list[str]:
    """Distinct titles of a HotpotQA question's supporting facts, sorted."""
    return sorted(set(example["supporting_facts"]["title"]))


def hotpot_supporting_titles(loader: Loader, qids: Iterable[str]) -> dict[str, list[str]]:
    """``qid -> supporting titles`` for the HotpotQA questions among ``qids``, in corpus order."""
    wanted = set(qids)
    return {
        example["id"]: supporting_titles(example)
        for config in HOTPOT.configs
        for split in SPLITS
        for example in loader(HOTPOT, config, split)
        if example["id"] in wanted
    }
