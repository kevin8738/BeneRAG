"""Two-branch Adaptive-RAG question classifier (Appendix D.3, Adaptive-RAG paragraph; Tables D.1, D.2, 15 and 16).

The Adaptive-RAG classifier chooses among no retrieval, single-step and iterative retrieval. With only the two
deployed branches its label collapses to "retrieve iff the cached no-retrieval answer has EM 0" (label B = retrieve,
A = skip). Classifier recipe: T5-Large in fp32 on the question text alone (no prefix, max length 384), AdamW lr 3e-5
with weight decay 0 on both parameter groups, linear decay without warmup, batch 32, seed 42, per-epoch shuffle
``default_rng(42 + epoch)``. Training data: 400 training questions per dataset drawn with
``DataFrame.sample(n=400, random_state=42)`` (1,200). Separate runs of 15, 20, 25, 30 and 35 epochs are selected by
two-class validation accuracy (p > 0.5), ties to fewer epochs. The score is P(retrieve) = softmax over the
first-decoder-step logits of 'A' and 'B', taken at 'B'; the threshold is the first maximizer of validation U_call
(F1 - 0.1 RR, Eq. (7)) over 0.02, 0.03, ..., 0.97.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from benerag.router.frame import SOURCE_DATASETS

MODEL_NAME = "t5-large"
MODEL_REVISION = "150ebc2c4b72291e770f58e6057481c8d2ed331a"  # pinned Hub commit
PER_DATASET_N = 400
LABEL_TOKENS = {"skip": "A", "retrieve": "B"}
EPOCH_SETTINGS = (15, 20, 25, 30, 35)
SEED = 42
TAU_GRID = np.arange(0.02, 0.98, 0.01)
PREDICT_BATCH = 100
NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")
FAITHFUL_QIDS_SHA256 = "94e0fdc742823090f71faef042e7ff14b078008e4d99df0c8a2a6da9d488db82"


@dataclass(frozen=True)
class TrainConfig:
    """Classifier training recipe (one run per epoch setting)."""

    epochs: int
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    lr: float = 3e-5
    weight_decay: float = 0.0
    batch_size: int = 32
    max_len: int = 384
    seed: int = SEED


def retrieve_labels(llm_em: Sequence[float]) -> np.ndarray:
    """Appendix D.3 labels: 1 (retrieve) when the cached no-retrieval answer has EM 0, else 0 (skip)."""
    return (np.asarray(llm_em, dtype=float) < 0.5).astype(int)


def sample_faithful(frame: pd.DataFrame, n_per_dataset: int = PER_DATASET_N, seed: int = SEED) -> pd.DataFrame:
    """Training sample of Appendix D.3: ``n_per_dataset`` (400) training questions per dataset, in dataset order."""
    train = frame[frame["split"] == "train"]
    parts = []
    for dataset in SOURCE_DATASETS:
        rows = train[train["dataset"] == dataset]
        parts.append(rows.sample(n=min(n_per_dataset, len(rows)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def qids_sha256(qids: Sequence[str]) -> str:
    """SHA-256 of the newline-joined qids (identifies the training sample)."""
    return hashlib.sha256("\n".join(qids).encode()).hexdigest()


def tau_candidates(_: np.ndarray) -> np.ndarray:
    """Threshold grid of Appendix D.3: 0.02, 0.03, ..., 0.97."""
    return TAU_GRID


def validation_accuracy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Two-class accuracy of p > 0.5 against the retrieve labels (6 decimals, as compared for selection)."""
    return round(float(((np.asarray(probabilities) > 0.5).astype(int) == np.asarray(labels)).mean()), 6)


def select_epochs(val_accuracy: Mapping[int, float]) -> int:
    """Epoch setting with the highest validation accuracy; ties go to fewer epochs (Appendix D.3)."""
    return max(val_accuracy, key=lambda epochs: (val_accuracy[epochs], -epochs))


def _seed_everything(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def _optimizer(model: Any, config: TrainConfig) -> Any:
    import torch

    named = list(model.named_parameters())
    groups = [
        {"params": [p for n, p in named if not any(nd in n for nd in NO_DECAY)], "weight_decay": config.weight_decay},
        {"params": [p for n, p in named if any(nd in n for nd in NO_DECAY)], "weight_decay": config.weight_decay},
    ]
    return torch.optim.AdamW(groups, lr=config.lr)


def label_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Token ids of the skip ('A') and retrieve ('B') labels."""
    return tuple(tokenizer(LABEL_TOKENS[key], add_special_tokens=False)["input_ids"][0] for key in ("skip", "retrieve"))


class AdaptiveRAGClassifier:
    """T5 classifier trained with the Appendix D.3 recipe for one epoch setting."""

    def __init__(self, config: TrainConfig, device: str):
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        _seed_everything(config.seed)
        self.config, self.device = config, device
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.model_revision)
        if tokenizer is None:
            raise RuntimeError(f"Could not load tokenizer for {config.model_name}")
        self.tokenizer = tokenizer
        self.model = T5ForConditionalGeneration.from_pretrained(config.model_name, revision=config.model_revision)
        self.model = self.model.float().to(device)
        self.label_ids = label_token_ids(self.tokenizer)

    def _encode(self, questions: Sequence[str]) -> Any:
        return self.tokenizer(
            list(questions), truncation=True, max_length=self.config.max_len, padding=True, return_tensors="pt"
        ).to(self.device)

    def _targets(self, labels: np.ndarray) -> Any:
        words = [LABEL_TOKENS["retrieve"] if y else LABEL_TOKENS["skip"] for y in labels]
        target = self.tokenizer(text_target=words, padding=True, return_tensors="pt")["input_ids"]
        target[target == self.tokenizer.pad_token_id] = -100
        return target.to(self.device)

    def train(
        self, questions: Sequence[str], labels: Sequence[int] | np.ndarray, log: Callable[[str], None] = print
    ) -> int:
        """Fine-tune on (question, retrieve label) pairs; returns the number of optimizer steps."""
        from transformers import get_scheduler

        cfg = self.config
        optimizer = _optimizer(self.model, cfg)
        steps_per_epoch = math.ceil(len(questions) / cfg.batch_size)
        scheduler = get_scheduler(
            "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=cfg.epochs * steps_per_epoch
        )
        texts = [str(q).strip() for q in questions]
        targets = np.asarray(labels)
        start, step = time.time(), 0
        for epoch in range(cfg.epochs):
            self.model.train()
            order = np.random.default_rng(cfg.seed + epoch).permutation(len(texts))
            for i in range(0, len(order), cfg.batch_size):
                rows = order[i : i + cfg.batch_size]
                loss = self.model(**self._encode([texts[j] for j in rows]), labels=self._targets(targets[rows])).loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
            log(
                f"[adaptive_rag e{cfg.epochs}] epoch {epoch + 1}/{cfg.epochs} loss {loss.item():.4f} "
                f"({time.time() - start:.0f}s)"
            )
        return step

    def predict(self, questions: Sequence[str], batch_size: int = PREDICT_BATCH) -> np.ndarray:
        """P(retrieve) per question (float32): first-token softmax over the skip / retrieve labels (Appendix D.3)."""
        import torch

        self.model.eval()
        texts = [str(q).strip() for q in questions]
        start_token = self.model.config.decoder_start_token_id
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                encoded = self._encode(texts[i : i + batch_size])
                decoder = torch.full(
                    (encoded["input_ids"].shape[0], 1), start_token, dtype=torch.long, device=self.device
                )
                logits = self.model(**encoded, decoder_input_ids=decoder).logits[:, 0, :]
                out.append(torch.softmax(logits[:, list(self.label_ids)], dim=-1)[:, 1].float().cpu().numpy())
        return np.concatenate(out)

    def save(self, directory: str) -> None:
        """Save the fine-tuned model and its tokenizer."""
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)


def run_epoch_setting(
    epochs: int,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    device: str,
    log: Callable[[str], None] = print,
    checkpoint_dir: str | None = None,
) -> dict[str, Any]:
    """Train one fresh classifier and predict validation and test probabilities."""
    start = time.time()
    classifier = AdaptiveRAGClassifier(TrainConfig(epochs=epochs), device)
    steps = classifier.train(train["question"].tolist(), train["adarag_label"].to_numpy(), log)
    val_prob, test_prob = classifier.predict(val["question"].tolist()), classifier.predict(test["question"].tolist())
    if checkpoint_dir:
        classifier.save(checkpoint_dir)
    return {"val_prob": val_prob, "test_prob": test_prob, "steps": steps, "seconds": round(time.time() - start, 1)}
