"""Raw files of the dataset-transfer sets of Appendix H.7 that are not read through ``datasets``.

Natural Questions: the seven ``dev/validation-*.parquet`` shards of ``google-research-datasets/natural_questions`` at
the pinned Hub commit. MuSiQue-Ans: ``musique_ans_v1.0_dev.jsonl`` from the official MuSiQue v1.0 data archive
(the Google Drive file linked by ``download_data.sh`` of github.com/StonyBrookNLP/musique). Every file is checked
against its pinned SHA-256; files already present with the right digest are not downloaded again. TriviaQA is read
through ``datasets`` (``benerag.data.transfer_sets.load_triviaqa``).
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from benerag.data import natural_questions as nq
from benerag.data.transfer_sets import MUSIQUE
from benerag.io import sha256_file

NQ_DIR = "natural_questions"
MUSIQUE_DIR = "musique"


def has_digest(path: str | Path, expected: str) -> bool:
    """Whether ``path`` exists and its SHA-256 equals ``expected``."""
    return Path(path).is_file() and sha256_file(path) == expected


def check_digest(path: str | Path, expected: str) -> Path:
    """``path`` after checking its SHA-256 (raises on a missing file or another digest)."""
    if not has_digest(path, expected):
        raise ValueError(f"{path}: missing or sha256 differs from {expected}")
    return Path(path)


def download_nq(raw_dir: str | Path) -> Path:
    """The NQ validation shards under ``<raw_dir>/natural_questions/dev/`` (pinned Hub commit, SHA-256 checked)."""
    from huggingface_hub import hf_hub_download

    snapshot = Path(raw_dir) / NQ_DIR
    for name, digest in nq.SHARDS.items():
        if not has_digest(snapshot / name, digest):
            hf_hub_download(nq.REPO_ID, name, repo_type="dataset", revision=nq.REVISION, local_dir=str(snapshot))
        check_digest(snapshot / name, digest)
    return snapshot


def download_musique(raw_dir: str | Path) -> Path:
    """``<raw_dir>/musique/musique_ans_v1.0_dev.jsonl`` extracted from the official data archive (SHA-256 checked)."""
    target = Path(raw_dir) / MUSIQUE_DIR / MUSIQUE["file"]
    if has_digest(target, MUSIQUE["sha256"]):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.parent / MUSIQUE["archive"]
    with urllib.request.urlopen(MUSIQUE["url"]) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 22)
    with zipfile.ZipFile(archive) as bundle, bundle.open(MUSIQUE["member"]) as member, target.open("wb") as stream:
        shutil.copyfileobj(member, stream, 1 << 22)
    archive.unlink()
    return check_digest(target, MUSIQUE["sha256"])


DOWNLOADS = {"nq": download_nq, "musique": download_musique}
