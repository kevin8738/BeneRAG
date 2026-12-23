from benerag.generation.prompts import job_messages
from benerag.protocols import generation as G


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


def test_prompt_strings():
    messages = job_messages("rag", "Who?", "Ctx")
    assert messages[0] == {"role": "system", "content": "Use the context. Answer with the shortest span that "
                                                         "answers the question. Do not explain."}
    assert messages[1]["content"] == "Context:\nCtx\n\nQuestion: Who?\nAnswer:"
    tok = FakeTokenizer()
    G.build_prompt(tok, "Who?", "Ctx")
    assert tok.calls[0] == {"add_generation_prompt": True, "tokenize": False, "enable_thinking": False}


def test_decoding_kwargs_greedy():
    eos, kwargs = G.decoding_kwargs(FakeTokenizer())
    assert eos == [1, 2]
    assert kwargs == {"do_sample": False, "max_new_tokens": 64, "repetition_penalty": 1.05,
                      "eos_token_id": [1, 2], "pad_token_id": 7}


def test_chunk_paths(tmp_path):
    assert G.part_path(tmp_path, 3, "w").name == "rag_c003_w.jsonl"
    assert not G.chunk_done(tmp_path, 3)
    G.done_path(tmp_path, 3, "w").write_text("{}", encoding="utf-8")
    assert G.chunk_done(tmp_path, 3)
