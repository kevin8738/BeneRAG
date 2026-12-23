"""SKR question-only self-knowledge classifier, a protocol adaptation (Appendix D.3; Tables D.1, D.2, 15 and 16).

The classifier is trained on the source generator's paired branch outcomes. Labels use exact match of the two cached
branches: no-retrieval EM 1 means the model knows the answer (skip, class 1, including both-correct pairs);
retrieval-only success means retrieve (class 0); both-wrong training pairs are discarded. Validation and test are
unfiltered. Classifier: bert-base-uncased pooler output + Linear(768, 2), input the question alone (max length 128),
unweighted cross entropy, AdamW lr 2e-5 with weight decay 0.01 at a constant rate, 10 epochs, batch 128, seed 42
(the same shuffle every epoch), bf16 autocast on CUDA, final epoch kept. The score is P(retrieve) = softmax
probability of class 0; the threshold is the first maximizer of validation U_call (F1 - 0.1 RR, Eq. (7)) over the
198 interior points of a 200-point grid spanning the validation scores.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benerag.policy import threshold_candidates

MODEL_NAME = "bert-base-uncased"
# Pinned Hub commit of bert-base-uncased (encoder and tokenizer of the Table D.1 SKR row).
MODEL_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEED = 42
CPU_THREADS = 4


@dataclass(frozen=True)
class TrainConfig:
    """SKR classifier training recipe."""

    epochs: int = 10
    batch_size: int = 128
    lr: float = 2e-5
    weight_decay: float = 0.01
    max_len: int = 128
    seed: int = SEED
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION


def build_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """SKR labels (Appendix D.3): ``discard`` (both EM 0) and ``skr_positive`` (llm EM 1 = skip)."""
    out = frame.copy()
    if not (out["llm_em"].isin([0, 1]).all() and out["rag_em"].isin([0, 1]).all()):
        raise ValueError("SKR labels need binary EM columns")
    out["discard"] = (out["llm_em"] == 0) & (out["rag_em"] == 0)
    out["skr_positive"] = (out["llm_em"] == 1).astype(int)
    return out


def label_counts(train: pd.DataFrame) -> dict[str, int]:
    """Training-label counts of Appendix D.3: full split, discarded and kept pairs, skip / retrieve labels."""
    kept = train[~train["discard"]]
    return {
        "full_train": len(train),
        "discarded": int(train["discard"].sum()),
        "retained": len(kept),
        "positive_skip": int(kept["skr_positive"].sum()),
        "negative_retrieve": int((kept["skr_positive"] == 0).sum()),
    }


def tau_candidates(val_scores: np.ndarray) -> np.ndarray:
    """Threshold grid of Appendix D.3: the 198 interior points of a 200-point min/max grid of the validation scores."""
    return threshold_candidates(val_scores, "linspace200")


def set_determinism(seed: int, cuda: bool) -> None:
    """Seeds and deterministic kernels of the SKR runs (4 CPU threads)."""
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(CPU_THREADS)


def build_classifier(model_name: str, local_files_only: bool = False, revision: str = MODEL_REVISION) -> Any:
    """bert-base-uncased encoder with a two-way linear head on the pooler output."""
    from torch import nn
    from transformers import BertModel

    class SKRClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = BertModel.from_pretrained(
                model_name, revision=revision, local_files_only=local_files_only, attn_implementation="sdpa"
            )
            self.head = nn.Linear(self.encoder.config.hidden_size, 2)

        def forward(self, encoded: Any) -> Any:
            return self.head(self.encoder(**encoded).pooler_output)

    return SKRClassifier()


class SKRTrainer:
    """Training and scoring of the SKR classifier on pre-tokenized questions."""

    def __init__(self, config: TrainConfig, device: str, local_files_only: bool = False):
        from transformers import AutoTokenizer

        self.config, self.device = config, device
        self.cuda = str(device).startswith("cuda")
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, revision=config.model_revision, local_files_only=local_files_only
        )
        if tokenizer is None:
            raise RuntimeError(f"Could not load tokenizer for {config.model_name}")
        self.tokenizer = tokenizer
        set_determinism(config.seed, self.cuda)
        self.model = build_classifier(config.model_name, local_files_only, config.model_revision).to(device)
        self.encoded: dict[str, Any] = {}
        self.labels: dict[str, np.ndarray] = {}

    def add_split(self, name: str, questions: list[str], labels: np.ndarray) -> None:
        """Tokenize a split once (truncation at ``max_len``)."""
        self.encoded[name] = self.tokenizer(questions, truncation=True, max_length=self.config.max_len)
        self.labels[name] = np.asarray(labels)

    def autocast(self) -> Any:
        """bf16 autocast on CUDA, plain fp32 on CPU."""
        import torch

        return torch.autocast(device_type="cuda" if self.cuda else "cpu", dtype=torch.bfloat16, enabled=self.cuda)

    def batches(self, name: str, shuffle: bool, batch_size: int) -> Iterator[tuple[Any, Any]]:
        """Padded batches of a split; the training order is ``default_rng(seed).permutation`` every epoch."""
        import torch

        n = len(self.labels[name])
        order = np.random.default_rng(self.config.seed).permutation(n) if shuffle else np.arange(n)
        for start in range(0, n, batch_size):
            rows = order[start : start + batch_size]
            features = [{k: v[i] for k, v in self.encoded[name].items()} for i in rows]
            encoded = self.tokenizer.pad(features, padding=True, return_tensors="pt").to(self.device)
            yield encoded, torch.tensor(self.labels[name][rows], device=self.device)

    def train(
        self,
        optimizer: Any,
        epochs: range,
        log: Callable[[str], None] = print,
        on_epoch_end: Callable[[int], None] | None = None,
    ) -> None:
        """Run the given epochs of unweighted cross-entropy training."""
        from torch import nn

        cfg = self.config
        steps_per_epoch = (len(self.labels["train"]) + cfg.batch_size - 1) // cfg.batch_size
        start = time.time()
        for epoch in epochs:
            self.model.train()
            for step, (encoded, target) in enumerate(self.batches("train", True, cfg.batch_size), 1):
                optimizer.zero_grad()
                with self.autocast():
                    loss = nn.functional.cross_entropy(self.model(encoded), target)
                loss.backward()
                optimizer.step()
                if step % 100 == 0 or step == steps_per_epoch:
                    log(
                        f"[skr] epoch {epoch + 1} step {step}/{steps_per_epoch} loss {loss.item():.4f} "
                        f"elapsed {time.time() - start:.0f}s"
                    )
            if on_epoch_end is not None:
                on_epoch_end(epoch + 1)

    def predict(self, name: str) -> np.ndarray:
        """P(retrieve) per question of a split (float64 copy of the float32 softmax)."""
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for encoded, _ in self.batches(name, False, self.config.batch_size * 2):
                with self.autocast():
                    logits = self.model(encoded)
                out.append(torch.softmax(logits.float(), dim=-1)[:, 0].cpu().numpy())
        return np.concatenate(out).astype(np.float64)


def make_optimizer(model: Any, config: TrainConfig) -> Any:
    """AdamW at a constant learning rate."""
    import torch

    return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)


def save_checkpoint(path: Path, model: Any, optimizer: Any, epoch: int, elapsed: float, cuda: bool) -> None:
    """Epoch checkpoint with model, optimizer and RNG states (for resuming)."""
    import torch

    with Path(path).open("xb") as stream:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if cuda else [],
                "elapsed_seconds": elapsed,
            },
            stream,
        )


def load_checkpoint(path: Path, model: Any, optimizer: Any, cuda: bool) -> tuple[int, float]:
    """Restore a checkpoint; returns (completed epochs, elapsed seconds)."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["rng"])
    if cuda:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return int(payload["epoch"]), float(payload["elapsed_seconds"])
