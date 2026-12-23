import pandas as pd
import pytest

from benerag.generation.prompts import job_messages
from benerag.protocols import generation as G
from benerag.protocols.collect import merge_answers


class FakeTokenizer:
    pad_token_id = 7
    padding_side = "left"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return "|".join(m["content"] for m in messages)

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 1, "<|endoftext|>": 2}[token]

    def __call__(self, prompts, *, return_tensors, padding):
        import torch
        from transformers import BatchEncoding

        assert return_tensors == "pt" and padding
        return BatchEncoding({"input_ids": torch.tensor([[1, 2]] * len(prompts))})

    def batch_decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return [f" answer {row[0]} " for row in tokens.tolist()]


class FakeModel:
    device = "cpu"

    def generate(self, **kwargs):
        import torch

        return torch.cat([kwargs["input_ids"], torch.tensor([[5, 1], [6, 8]])], dim=1)


def test_generate_batch_decodes_only_new_tokens_and_reports_cutoff():
    tokenizer = FakeTokenizer()
    eos, kwargs = G.decoding_kwargs(tokenizer)
    answers, cut = G.generate_batch(tokenizer, FakeModel(), ["A", "B"], kwargs, eos)
    assert answers == ["answer 5", "answer 6"]
    assert cut == [False, True]


def test_prompt_strings():
    messages = job_messages("rag", "Who?", "Ctx")
    assert messages[0] == {
        "role": "system",
        "content": "Use the context. Answer with the shortest span that answers the question. Do not explain.",
    }
    assert messages[1]["content"] == "Context:\nCtx\n\nQuestion: Who?\nAnswer:"
    tok = FakeTokenizer()
    G.build_prompt(tok, "Who?", "Ctx")
    assert tok.calls[0] == {"add_generation_prompt": True, "tokenize": False, "enable_thinking": False}


def test_decoding_kwargs_greedy():
    eos, kwargs = G.decoding_kwargs(FakeTokenizer())
    assert eos == [1, 2]
    assert kwargs == {
        "do_sample": False,
        "max_new_tokens": 64,
        "repetition_penalty": 1.05,
        "eos_token_id": [1, 2],
        "pad_token_id": 7,
    }


def test_chunk_paths(tmp_path):
    assert G.part_path(tmp_path, 3, "w").name == "rag_c003_w.jsonl"
    assert not G.chunk_done(tmp_path, 3)
    G.done_path(tmp_path, 3, "w").write_text("{}", encoding="utf-8")
    assert G.chunk_done(tmp_path, 3)


@pytest.fixture
def inputs():
    return pd.DataFrame(
        {
            "key": ["a", "b"],
            "qid": ["a", "b"],
            "split": ["test"] * 2,
            "dataset": ["d"] * 2,
            "question": ["Who?", "When?"],
            "context": ["Paris", "Yesterday"],
        }
    )


def test_protocol_resume_and_collection_are_bound_to_inputs(tmp_path, monkeypatch, inputs):
    calls = []

    def generate(tok, model, prompts, kwargs, eos):
        calls.append(prompts)
        return ["yes"] * len(prompts), [False] * len(prompts)

    monkeypatch.setattr(G, "generate_batch", generate)

    def run(rows, size=2, worker="w"):
        G.generate_protocol(rows, tmp_path, FakeTokenizer(), FakeModel(), size, worker)

    run(inputs)
    run(inputs, worker="second")
    assert len(calls) == 1
    assert merge_answers(inputs, tmp_path)["answer"].tolist() == ["yes", "yes"]
    for changed in [inputs.assign(context=["London", "Yesterday"]), inputs.iloc[::-1]]:
        with pytest.raises(ValueError):
            run(changed)
        with pytest.raises(ValueError):
            merge_answers(changed, tmp_path)
    with pytest.raises(ValueError):
        run(inputs, size=1, worker="new")
    monkeypatch.setattr(G, "MODEL_REVISION", "changed")
    with pytest.raises(ValueError):
        run(inputs)
    with pytest.raises(ValueError):
        merge_answers(inputs, tmp_path)
    assert len(calls) == 1


def test_protocol_interruption_preserves_original_batch(tmp_path, monkeypatch, inputs):
    calls = []

    def generate(tok, model, prompts, kwargs, eos):
        calls.append(prompts)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return ["yes"], [False]

    monkeypatch.setattr(G, "generate_batch", generate)

    def run(rows):
        G.generate_protocol(rows, tmp_path, FakeTokenizer(), FakeModel(), 1)

    with pytest.raises(RuntimeError, match="interrupted"):
        run(inputs)
    original = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError):
        run(inputs.assign(question=["Changed", "When?"]))
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == original
    run(inputs)
    assert len(calls) == 3
    assert G.chunk_done(tmp_path, 0)


def test_resume_rejects_unbound_or_corrupted_answers(tmp_path, monkeypatch, inputs):
    monkeypatch.setattr(G, "generate_batch", lambda *args: (["yes", "yes"], [False, False]))
    G.generate_protocol(inputs, tmp_path, FakeTokenizer(), FakeModel(), 2)
    part = G.part_path(tmp_path, 0, "local")
    part.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        G.generate_protocol(inputs, tmp_path, FakeTokenizer(), FakeModel(), 2)
    (tmp_path / "generation_settings_local.json").unlink()
    with pytest.raises(ValueError, match="missing generation settings"):
        G.generate_protocol(inputs, tmp_path, FakeTokenizer(), FakeModel(), 2)
    with pytest.raises(ValueError, match="missing generation settings"):
        merge_answers(inputs, tmp_path)
