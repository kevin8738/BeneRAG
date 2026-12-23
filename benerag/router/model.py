"""Estimator network f_theta of Eq. (5) (Section 3.2, Appendix C.1): DeBERTa-v3-base, mean pooling, 768 -> 256 -> 1.

The encoder's final hidden layer is mean-pooled over non-padding tokens and a two-layer head (hidden 256, GELU,
dropout 0.1) maps it to one logit per text; the routing score b_theta(q) is its sigmoid. The module layout (``enc``
and ``head`` with Linear-GELU-Dropout(0.1)-Linear) matches the saved checkpoints, so their ``state_dict`` loads with
``strict=True``. ``token_lengths`` counts the encoder tokens of a text before truncation, the quantity of the
256-token check of Appendix D.1.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

ENCODER_NAME = "microsoft/deberta-v3-base"
# Pinned Hub commits of the encoders the routers were trained from (initial weights and tokenizer).
ENCODER_REVISIONS = {ENCODER_NAME: "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"}
HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.1
CUBLAS_WORKSPACE = ":4096:8"


def make_deterministic(seed: int) -> None:
    """Deterministic training settings (Appendix C.3): deterministic kernels, no TF32, seeded torch / numpy
    generators."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean of the token states over non-padding positions."""
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


class BenefitRouter(nn.Module):
    """f_theta of Eq. (5): encoder + pooled MLP head producing one logit per serialized observation."""

    def __init__(self, encoder_name: str = ENCODER_NAME):
        super().__init__()
        from transformers import AutoModel

        self.enc = AutoModel.from_pretrained(encoder_name, revision=ENCODER_REVISIONS.get(encoder_name),
                                             dtype=torch.float32)
        hidden = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Linear(hidden, HEAD_HIDDEN), nn.GELU(), nn.Dropout(HEAD_DROPOUT),
                                  nn.Linear(HEAD_HIDDEN, 1))

    def forward(self, encoding: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.enc(**encoding).last_hidden_state
        return self.head(masked_mean_pool(hidden, encoding["attention_mask"])).squeeze(-1)


def load_tokenizer(encoder_name: str = ENCODER_NAME):
    """The encoder's tokenizer at its pinned Hub commit."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(encoder_name, revision=ENCODER_REVISIONS.get(encoder_name))


def tokenize(tokenizer, texts: list[str], max_len: int) -> dict[str, torch.Tensor]:
    """Batch encoding with truncation to ``max_len`` tokens (256, Appendix C.1) and padding to the longest text of the
    batch."""
    return tokenizer(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")


def token_lengths(tokenizer, texts: Sequence[str], batch_size: int = 4096) -> np.ndarray:
    """Encoder tokens of each text, special tokens included, without the truncation of ``tokenize``: a text is read
    in full by the router when its length is at most the 256-token limit (Appendix C.1, checked in Appendix D.1)."""
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        lengths += [len(ids) for ids in tokenizer(list(texts[start:start + batch_size]))["input_ids"]]
    return np.asarray(lengths, dtype=np.int64)
