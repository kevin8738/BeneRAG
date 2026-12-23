import hashlib
import zipfile

import pytest

from benerag.data import raw_sources
from benerag.data.transfer_sets import MUSIQUE


def test_check_digest(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert raw_sources.check_digest(path, digest) == path
    with pytest.raises(ValueError):
        raw_sources.check_digest(path, "0" * 64)
    with pytest.raises(ValueError):
        raw_sources.check_digest(tmp_path / "missing", digest)


def test_musique_is_extracted_from_the_archive_and_checked(tmp_path, monkeypatch):
    payload = b'{"id": "2hop__1"}\n'
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(MUSIQUE["member"], payload)
        bundle.writestr("data/other.jsonl", b"x")
    monkeypatch.setitem(MUSIQUE, "url", archive.as_uri())
    monkeypatch.setitem(MUSIQUE, "sha256", hashlib.sha256(payload).hexdigest())
    target = raw_sources.download_musique(tmp_path / "raw")
    assert target == tmp_path / "raw" / "musique" / MUSIQUE["file"] and target.read_bytes() == payload
    assert sorted(p.name for p in target.parent.iterdir()) == [MUSIQUE["file"]]
    archive.unlink()
    assert raw_sources.download_musique(tmp_path / "raw") == target
