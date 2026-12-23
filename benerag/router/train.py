"""Training of every router estimator: BeneRAG (Section 3.2, Eq. (5)) and the controls of Appendix D.1.

All estimators share the recipe of Appendix C.1: DeBERTa-v3-base fine-tuned end to end with the pooled
768 -> 256 -> 1 head, 256-token inputs, AdamW (lr 2e-5, weight decay 0.01), one-cycle schedule with 10% warm-up,
2 epochs, batch 32, fp32 with deterministic kernels (Appendix C.3). Training rows are visited in one seeded
permutation (``default_rng(seed)``), the same in every epoch. Estimators differ only in their target, their input
text and whether the BCE is weighted:

  benerag      z_ben (Eq. (3)),   full observation,  BCE weighted by w = max(|Delta|, 0.05) / training mean
  fb           z_ben,             full observation,  unweighted BCE (F-B, the magnitude-weighting ablation)
  fc           z_cor (Eq. (10)),  full observation,  unweighted BCE (F-C, correctness control)
  qb           z_ben,             question only,     unweighted BCE (Q-B)
  qc           z_cor,             question only,     unweighted BCE (Q-C)
  qb_weighted  z_ben,             question only,     magnitude-weighted BCE (weighted Q-B control, Appendix H.2)

Scores are b_theta = sigmoid(logit) on the validation and test rows, predicted in frame order with batches of
2 x batch size.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from benerag.labels import BENEFIT_EPS, WEIGHT_FLOOR, benefit_label, correctness_label, magnitude_weights
from benerag.router import REFERENCE_SEED
from benerag.router.frame import split_frame
from benerag.router.model import ENCODER_NAME, BenefitRouter, load_tokenizer, make_deterministic, tokenize
from benerag.router.serialize import MAX_TOKENS, restrict_texts

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """Optimization settings of Appendix C.1, shared by every estimator."""

    seed: int = REFERENCE_SEED
    epochs: int = 2
    batch_size: int = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    pct_start: float = 0.1
    max_len: int = MAX_TOKENS
    encoder: str = ENCODER_NAME
    log_every: int = 400


def _benefit_target(frame: pd.DataFrame, eps: float) -> np.ndarray:
    return benefit_label(frame["llm_f1"].to_numpy(), frame["rag_f1"].to_numpy(), eps)


def _correctness_target(frame: pd.DataFrame, eps: float) -> np.ndarray:
    return correctness_label(frame["llm_f1"].to_numpy())


TARGETS: dict[str, Callable[[pd.DataFrame, float], np.ndarray]] = {
    "benefit": _benefit_target,
    "correctness": _correctness_target,
}


@dataclass(frozen=True)
class Estimator:
    """What an estimator learns: its target label, its input text and whether its BCE is magnitude-weighted."""

    name: str
    target: str
    text_variant: str
    weighted: bool
    description: str


ESTIMATORS: dict[str, Estimator] = {e.name: e for e in (
    Estimator("benerag", "benefit", "full", True, "BeneRAG: magnitude-weighted BCE on z_ben, full observation"),
    Estimator("fb", "benefit", "full", False, "F-B: unweighted BCE on z_ben, full observation"),
    Estimator("fc", "correctness", "full", False, "F-C: BCE on z_cor = 1[y0 < 0.5], full observation"),
    Estimator("qb", "benefit", "question", False, "Q-B: unweighted BCE on z_ben, question only"),
    Estimator("qc", "correctness", "question", False, "Q-C: BCE on z_cor, question only"),
    Estimator("qb_weighted", "benefit", "question", True, "weighted Q-B: magnitude-weighted BCE on z_ben, question only"),
)}


def prepare_inputs(frame: pd.DataFrame, estimator: Estimator, eps: float = BENEFIT_EPS,
                   text_variant: str | None = None, weight_floor: float = WEIGHT_FLOOR) -> pd.DataFrame:
    """Copy of the frame with the training ``label``, the input ``text`` of the variant and, for weighted
    estimators, the magnitude ``weight`` of Section 3.2.

    ``eps`` changes only the benefit label (Table 14); the weight floor stays at ``weight_floor``. ``text_variant``
    overrides the estimator's input text (input ablation, Table 11).
    """
    data = frame.copy()
    data["qid"] = data["qid"].astype(str)
    data["label"] = TARGETS[estimator.target](data, eps)
    variant = text_variant or estimator.text_variant
    data["text"] = restrict_texts(data["text"], variant)
    if estimator.weighted:
        train_mask = (data["split"] == "train").to_numpy()
        data["weight"] = magnitude_weights(data["llm_f1"].to_numpy(), data["rag_f1"].to_numpy(), train_mask,
                                           weight_floor)
    return data


def batch_order(n: int, seed: int, shuffle: bool) -> np.ndarray:
    """Seeded permutation of the training rows (identical in every epoch) or the frame order."""
    return np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)


def iterate_batches(part: pd.DataFrame, tokenizer, max_len: int, batch_size: int, order: np.ndarray,
                    weighted: bool) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]]:
    """Tokenized batches with float32 labels and, for weighted estimators, float32 weights."""
    for start in range(0, len(order), batch_size):
        sub = part.iloc[order[start:start + batch_size]]
        encoding = tokenize(tokenizer, sub["text"].tolist(), max_len)
        labels = torch.tensor(sub["label"].to_numpy(np.float32))
        weights = torch.tensor(sub["weight"].to_numpy(np.float32)) if weighted else None
        yield encoding, labels, weights


@dataclass
class TrainResult:
    """Validation / test scores in frame order and their rows."""

    val_scores: np.ndarray
    test_scores: np.ndarray
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame


def _to_device(encoding: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in encoding.items()}


def _fit(model: BenefitRouter, train: pd.DataFrame, tokenizer, config: TrainConfig, device: str,
         weighted: bool) -> None:
    """Minimize L = mean_train[w_i BCE(b_theta(q_i), z_i)] (Section 3.2; w_i = 1 for unweighted estimators)."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    steps = config.epochs * ((len(train) + config.batch_size - 1) // config.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.lr, total_steps=steps,
                                                   pct_start=config.pct_start)
    order = batch_order(len(train), config.seed, shuffle=True)
    step = 0
    for _ in range(config.epochs):
        model.train()
        for encoding, labels, weights in iterate_batches(train, tokenizer, config.max_len, config.batch_size,
                                                         order, weighted):
            optimizer.zero_grad()
            logits = model(_to_device(encoding, device))
            weight = weights.to(device) if weights is not None else None
            loss = F.binary_cross_entropy_with_logits(logits, labels.to(device), weight=weight)
            loss.backward()
            optimizer.step()
            schedule.step()
            step += 1
            if step % config.log_every == 0:
                log.info("step %d/%d loss %.4f", step, steps, float(loss.detach()))


@torch.no_grad()
def predict_scores(model: BenefitRouter, part: pd.DataFrame, tokenizer, max_len: int, batch_size: int,
                   device: str) -> np.ndarray:
    """sigmoid(logit) for every row of ``part`` in frame order (float32)."""
    model.eval()
    order = batch_order(len(part), 0, shuffle=False)
    out = [torch.sigmoid(model(_to_device(encoding, device))).cpu().numpy()
           for encoding, _, _ in iterate_batches(part, tokenizer, max_len, batch_size, order, weighted=False)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def checkpoint_payload(model: BenefitRouter, estimator: Estimator, config: TrainConfig, tag: str) -> dict:
    """Checkpoint dict loadable by ``benerag.router.score.load_checkpoint``."""
    return {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "encoder": config.encoder,
            "max_len": config.max_len, "seed": config.seed, "epochs": config.epochs,
            "batch_size": config.batch_size, "tag": tag, "estimator": estimator.name,
            "text_variant": estimator.text_variant}


def train_router(frame: pd.DataFrame, estimator: Estimator, config: TrainConfig | None = None,
                 device: str = "cpu", eps: float = BENEFIT_EPS, text_variant: str | None = None,
                 checkpoint_path: str | Path | None = None, tag: str = "") -> TrainResult:
    """Train one estimator on the frame's train rows and score its validation and test rows (Eq. (5))."""
    config = config or TrainConfig()
    if text_variant is not None:
        estimator = replace(estimator, text_variant=text_variant)
    parts = split_frame(prepare_inputs(frame, estimator, eps))
    tokenizer = load_tokenizer(config.encoder)
    make_deterministic(config.seed)
    model = BenefitRouter(config.encoder).to(device)
    _fit(model, parts["train"], tokenizer, config, device, estimator.weighted)
    predict_batch = config.batch_size * 2
    val_scores = predict_scores(model, parts["val"], tokenizer, config.max_len, predict_batch, device)
    test_scores = predict_scores(model, parts["test"], tokenizer, config.max_len, predict_batch, device)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_payload(model, estimator, config, tag or estimator.name), checkpoint_path)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return TrainResult(val_scores, test_scores, parts["val"], parts["test"])
