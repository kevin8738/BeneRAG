"""The committed canonical split list under ``splits/`` (Appendix A.3)."""

import pandas as pd

from benerag.paths import REPO_ROOT, canonical_split_path
from benerag.router.frame import CANONICAL_SPLIT_SIZES


def test_split_list_lives_in_the_repository(monkeypatch, tmp_path):
    monkeypatch.setenv("BENERAG_DATA", str(tmp_path))
    assert canonical_split_path() == REPO_ROOT / "splits" / "canonical_split.csv"


def test_canonical_split_sizes_and_qid_order():
    table = pd.read_csv(canonical_split_path(), dtype=str)
    assert table.columns.tolist() == ["qid", "split"] and table["qid"].is_unique
    assert table["split"].value_counts().to_dict() == CANONICAL_SPLIT_SIZES
    assert table["qid"].tolist() == sorted(table["qid"])
