"""Routing scores b_theta(q) of Eq. (5) from a saved router checkpoint, and the score files every evaluation reads.

Score files are ``<stem>_val.csv`` / ``<stem>_test.csv`` with columns ``qid, score`` (one pair per trained router,
frame order); ``benerag.io.ScoreRegistry`` can also read named columns of other score tables through a score map.
Frozen checkpoints score other observation texts in the transfer experiments (Section 4.4) and in the
repeated-observation and input-swap analyses of Appendix F.2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benerag.io import write_scores
from benerag.router.model import BenefitRouter, load_tokenizer, make_deterministic, tokenize

SCORE_BATCH = 64


def load_checkpoint(path: str | Path) -> dict:
    """Checkpoint payload (``state_dict``, ``encoder``, ``max_len`` and run metadata) of a router."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    missing = {"state_dict", "encoder", "max_len"} - set(payload)
    if missing:
        raise ValueError(f"{path}: checkpoint lacks {sorted(missing)}")
    return payload


def router_from_checkpoint(payload: Mapping) -> BenefitRouter:
    """Router module with the checkpoint weights loaded strictly."""
    model = BenefitRouter(payload["encoder"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model


@torch.no_grad()
def score_texts(model: BenefitRouter, tokenizer, texts: Sequence[str], max_len: int, device: str = "cpu",
                batch_size: int = SCORE_BATCH) -> np.ndarray:
    """b_theta = sigmoid(f_theta) of each text (Eq. (5)), batched in the given order (float32)."""
    model.to(device).eval()
    out = []
    for start in range(0, len(texts), batch_size):
        encoding = tokenize(tokenizer, list(texts[start:start + batch_size]), max_len)
        encoding = {k: v.to(device) for k, v in encoding.items()}
        out.append(torch.sigmoid(model(encoding)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def score_checkpoint(path: str | Path, texts: Sequence[str], device: str = "cpu",
                     batch_size: int = SCORE_BATCH) -> np.ndarray:
    """Load a checkpoint and score the texts with deterministic kernels (Appendix C.3)."""
    payload = load_checkpoint(path)
    make_deterministic(int(payload.get("seed", 42)))
    tokenizer = load_tokenizer(payload["encoder"])
    model = router_from_checkpoint(payload)
    return score_texts(model, tokenizer, texts, int(payload["max_len"]), device, batch_size)


def write_run_scores(out_dir: str | Path, stem: str, val: pd.DataFrame, val_scores: np.ndarray,
                     test: pd.DataFrame, test_scores: np.ndarray) -> list[Path]:
    """Write ``<stem>_val.csv`` and ``<stem>_test.csv`` (``qid, score``); returns both paths."""
    out_dir = Path(out_dir)
    return [write_scores(out_dir / f"{stem}_val.csv", val["qid"], val_scores),
            write_scores(out_dir / f"{stem}_test.csv", test["qid"], test_scores)]
