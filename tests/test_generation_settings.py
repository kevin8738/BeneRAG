from benerag.generation import api
from benerag.generation.settings import BRANCH_GENERATORS, GENERATORS, QWEN3_EOS, source_settings_check


def test_source_decoding_matches_the_reported_protocol():
    spec = GENERATORS["qwen35_9b"]
    assert spec.decoding("llm").generate_kwargs() == {
        "do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 20, "num_return_sequences": 5,
        "max_new_tokens": 64, "repetition_penalty": 1.05}
    assert spec.decoding("conf").generate_kwargs() == {"do_sample": False, "max_new_tokens": 8,
                                                        "repetition_penalty": 1.05}
    assert spec.decoding("rag").generate_kwargs() == {"do_sample": False, "max_new_tokens": 64,
                                                       "repetition_penalty": 1.05}
    assert spec.chat_template_kwargs == {"enable_thinking": False}
    assert spec.revision == "c202236235762e1c871ad0ccb60c8ee5ba337b9a" and spec.seeding == "chunk"
    assert set(source_settings_check()) == {"llm", "conf", "rag"}


def test_qwen25_branch_generator():
    # Table 4 / Appendix H.1 target and Appendix H.9 source generator: the source decoding protocol of Appendix A.1.
    spec = GENERATORS["qwen25_7b"]
    assert "qwen25_7b" in BRANCH_GENERATORS
    assert spec.model == "Qwen/Qwen2.5-7B-Instruct" and spec.revision == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert spec.seeding == "chunk" and spec.eos_tokens == QWEN3_EOS and spec.chat_template_kwargs == {}
    assert source_settings_check("qwen25_7b") == source_settings_check()


def test_target_registry():
    assert set(GENERATORS) == {"qwen35_9b", "qwen25_7b", "llama", "phi", "exaone", "gpt41", "claude"}
    assert GENERATORS["llama"].decoding("llm").num_return_sequences == 3
    assert GENERATORS["exaone"].trust_remote_code
    assert GENERATORS["phi"].decoding("llm", k=2).num_return_sequences == 2
    assert {GENERATORS[k].backend for k in ("gpt41", "claude")} == {"openai", "anthropic"}


def test_api_requests():
    assert api.OPENAI_REQUESTS["llm"].params == {"temperature": 0.8, "top_p": 0.95, "n": 3, "max_tokens": 64}
    assert api.OPENAI_REQUESTS["conf"].params == {"temperature": 0.0, "max_tokens": 8}
    assert api.ANTHROPIC_REQUESTS["llm"].calls == 3 and "top_p" not in api.ANTHROPIC_REQUESTS["llm"].params
    assert set(api.ANTHROPIC_REQUESTS) == {"llm", "rag", "conf_requery"}
    assert api.ANTHROPIC_REQUESTS["conf_requery"].model == "claude-sonnet-4-5-20250929"
    assert api.ANTHROPIC_REQUESTS["conf_requery"].params == {"temperature": 0.0, "max_tokens": 1024}
    replies = [api.Reply(t) for t in ("a", "A", "b")]
    assert api.api_record("llm", "q", replies) == {"qid": "q", "answer": "a", "samples": ["a", "A", "b"]}
    assert api.api_record("extra", "q", replies[:2]) == {"qid": "q", "samples_4_5": ["a", "A"]}
    assert api.api_record("conf", "q", [api.Reply("0.8", "end_turn")]) == {"qid": "q", "raw": "0.8"}
