import pytest

from benerag.protocols.pool_contexts import POOL_CONTEXT_SPECS
from benerag.protocols.registry import PROTOCOLS, RETRIEVAL_SENSITIVITY_CONFIGS, get_protocol


def test_registry_names_and_lookup():
    assert set(PROTOCOLS) == {
        "clean",
        "ratio_1to1",
        "ratio_1to2",
        "context_2000",
        "partial_evidence",
        "retrieval_sensitivity",
        "shared_corpus",
        "bge_pool",
    }
    assert get_protocol("clean").name == "clean"
    with pytest.raises(KeyError):
        get_protocol("unknown")


def test_retrainable_protocols():
    assert [name for name, p in PROTOCOLS.items() if p.retrainable] == ["clean", "shared_corpus", "bge_pool"]


def test_context_files_are_registered():
    for protocol in PROTOCOLS.values():
        if protocol.context == "jsonl":
            assert protocol.context_files
    sensitivity = get_protocol("retrieval_sensitivity")
    assert sensitivity.configs == RETRIEVAL_SENSITIVITY_CONFIGS
    assert len(sensitivity.context_files) == len(sensitivity.configs)
    pool_built = [f for p in PROTOCOLS.values() for f in p.context_files if not f.startswith("bge_pool")]
    assert set(pool_built) <= set(POOL_CONTEXT_SPECS)


def test_protocol_paths_follow_the_roots(monkeypatch, tmp_path):
    from benerag import paths

    monkeypatch.setenv("BENERAG_DATA", str(tmp_path / "d"))
    monkeypatch.setenv("BENERAG_OUTPUTS", str(tmp_path / "o"))
    assert paths.protocol_context_path("ratio_1to1") == tmp_path / "d" / "contexts" / "ratio_1to1.jsonl"
    assert paths.protocol_context_path("bge_pool_test") == tmp_path / "d" / "bge_pool" / "test" / "contexts.jsonl"
    assert paths.protocol_frame_path("clean") == tmp_path / "o" / "protocols" / "clean" / "frame.parquet"
    assert paths.score_stem(paths.run_stem("benerag", tag="clean")).name == "benerag_clean_s42"
    assert paths.router_frame_path(1).name == "router_frame_qwen35_9b_k1.parquet"
    assert paths.canonical_frame_path().name == "router_frame_qwen35_9b.parquet"


def test_expected_sizes():
    assert get_protocol("shared_corpus").n_questions == 82_759
    assert get_protocol("retrieval_sensitivity").n_questions == 6 * 10_000
    assert get_protocol("partial_evidence").n_questions == 4_185
