"""Routers scored one question at a time inside the timed execution benchmark (Table 16; Appendix G.5).

``TextRouter`` is a benefit-router checkpoint (BeneRAG on the observation text, Q-B on ``Question: <q>``).
``SkrRouter`` is the SKR self-knowledge classifier (BERT pooler + linear head, bf16 autocast on CUDA, first question
line, 128 tokens; retrieval score = probability of class 0). ``AdaptiveRagRouter`` is the Adaptive-RAG T5 classifier
saved with ``save_pretrained`` (first question line, 384 tokens, one decoder step; retrieval score = probability of
label token ``B`` against ``A``).
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

SKR_MAX_LEN = 128
ADAPTIVE_RAG_MAX_LEN = 384
ADAPTIVE_RAG_LABELS = ("A", "B")


def first_line(question: str) -> str:
    """The question's first line (the router input of the question-only baselines)."""
    return question.split("\n")[0]


class TextRouter:
    """Benefit-router checkpoint scoring one text: sigmoid of the head's logit."""

    def __init__(self, checkpoint: str | Path, device: str, tau: float):
        from benerag.router.model import load_tokenizer
        from benerag.router.score import load_checkpoint, router_from_checkpoint

        payload = load_checkpoint(checkpoint)
        self.device, self.tau = device, float(tau)
        self.max_len = int(payload["max_len"])
        self.tokenizer = load_tokenizer(payload["encoder"])
        self.model = router_from_checkpoint(payload).to(device).eval()

    def score(self, text: str) -> float:
        import torch

        encoded = self.tokenizer(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            return float(torch.sigmoid(self.model(encoded)).item())

    def input_tokens(self, text: str) -> int:
        """Encoder tokens of a text after truncation (recorded outside the timed span)."""
        return len(self.tokenizer(text, truncation=True, max_length=self.max_len)["input_ids"])


class SkrRouter:
    """SKR classifier; ``score`` returns (retrieval probability, input tokens)."""

    def __init__(self, checkpoint: str | Path, device: str, tau: float):
        import torch
        from transformers import AutoTokenizer

        from benerag.baselines import skr

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = skr.build_classifier(skr.MODEL_NAME, revision=skr.MODEL_REVISION)
        model.load_state_dict(payload["model"])
        self.torch, self.device, self.tau = torch, device, float(tau)
        self.model = model.to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(skr.MODEL_NAME, revision=skr.MODEL_REVISION)
        if tokenizer is None:
            raise RuntimeError(f"Could not load tokenizer for {skr.MODEL_NAME}")
        self.tokenizer = tokenizer

    def score(self, question: str) -> tuple[float, int]:
        torch = self.torch
        encoded = self.tokenizer(
            [first_line(question)], truncation=True, max_length=SKR_MAX_LEN, return_tensors="pt"
        ).to(self.device)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.startswith("cuda") else nullcontext()
        with torch.no_grad(), autocast:
            logits = self.model(encoded)
        return float(torch.softmax(logits.float(), dim=-1)[0, 0].item()), int(encoded["input_ids"].shape[1])


class AdaptiveRagRouter:
    """Adaptive-RAG T5 classifier; ``score`` returns (retrieval probability, input tokens)."""

    def __init__(self, checkpoint_dir: str | Path, device: str, tau: float):
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        self.torch, self.device, self.tau = torch, device, float(tau)
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
        if tokenizer is None:
            raise RuntimeError(f"Could not load tokenizer from {checkpoint_dir}")
        self.tokenizer = tokenizer
        model = T5ForConditionalGeneration.from_pretrained(str(checkpoint_dir), dtype=torch.float32)
        self.model = model.float().to(device).eval()
        self.label_ids = [
            int(self.tokenizer(label, add_special_tokens=False)["input_ids"][0]) for label in ADAPTIVE_RAG_LABELS
        ]

    def score(self, question: str) -> tuple[float, int]:
        torch = self.torch
        encoded = self.tokenizer(
            [first_line(question).strip()],
            truncation=True,
            max_length=ADAPTIVE_RAG_MAX_LEN,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        decoder = torch.full((1, 1), self.model.config.decoder_start_token_id, dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(**encoded, decoder_input_ids=decoder).logits[:, 0, :]
        probability = torch.softmax(logits[:, self.label_ids], dim=-1)[0, 1].float().item()
        return float(probability), int(encoded["input_ids"].shape[1])
