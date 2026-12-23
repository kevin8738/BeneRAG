import numpy as np

from benerag.router.model import token_lengths


class WordTokenizer:
    """Tokenizer stand-in: one id per whitespace word plus [CLS] / [SEP]; records the call arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return {"input_ids": [[1] + [5] * len(t.split()) + [2] for t in texts]}


def test_token_lengths_count_special_tokens_without_truncation():
    tokenizer = WordTokenizer()
    texts = ["Question: a b", "Question: " + " ".join(["w"] * 300), "Sample 1: x"]
    lengths = token_lengths(tokenizer, texts, batch_size=2)
    assert lengths.tolist() == [5, 303, 5] and lengths.dtype == np.int64
    assert [len(batch) for batch, _ in tokenizer.calls] == [2, 1]
    assert all(kwargs == {} for _, kwargs in tokenizer.calls)
    assert int((lengths > 256).sum()) == 1
