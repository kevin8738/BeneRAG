"""BGE dense retrieval of Appendix H.8 (Tables H.4 and H.5): BGE-mined candidate pools and dense top-3 contexts.

The BGE-mined pools change only the distractor miner of the canonical builder: the pool chunks are scored by the
cosine between the prefixed question and each chunk (normalized ``BAAI/bge-base-en-v1.5`` embeddings, float32 matmul
cast to float64 before ``argpartition``). A dense context ranks a candidate pool by the dot product of normalized
embeddings with a stable descending sort (ties keep the pool order) and keeps the top-3, cut to 700 characters.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np

from benerag.data.chunking import join_context

MODEL = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ENCODE_BATCH = 128
QUESTION_BLOCK = 1024


def pool_sha256(pool: Sequence[str]) -> str:
    """SHA-256 of the JSON list of pool chunks (the pool identity stored with every record)."""
    return hashlib.sha256(json.dumps(list(pool), ensure_ascii=False).encode()).hexdigest()


def pool_record(qid: str, pool: Sequence[str], n_own: int) -> dict:
    """Stored pool record: the candidate chunks (own chunks first), the number of own chunks and the pool hash."""
    return {"qid": qid, "pool": list(pool), "n_own": n_own, "pool_sha256": pool_sha256(pool)}


def dense_ranking(similarities: Sequence[float] | np.ndarray) -> list[int]:
    """Pool indices by descending similarity; ties keep ascending pool order."""
    return np.argsort(-np.asarray(similarities), kind="stable").tolist()


def dense_similarities(pool_embeddings: Sequence[np.ndarray], query_embedding: np.ndarray) -> np.ndarray:
    """Dot product of each pool embedding with the query embedding."""
    return np.asarray([np.dot(e, query_embedding) for e in pool_embeddings])


def dense_context_record(pool: dict, ranking: Sequence[int]) -> dict:
    """Stored dense context record for one pool record."""
    return {
        "qid": pool["qid"],
        "context": join_context(pool["pool"], ranking),
        "dense_rank": list(ranking),
        "pool_sha256": pool["pool_sha256"],
    }


def load_encoder(device: str = "cpu", revision: str | None = MODEL_REVISION):
    """The BGE sentence encoder at its pinned Hub commit (local files only)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, device=device, revision=revision, local_files_only=True).eval()


def encode(model, texts: Sequence[str], prefix: str = "") -> np.ndarray:
    """Normalized embeddings of ``prefix + text`` for each text."""
    return model.encode(
        [prefix + str(t) for t in texts],
        batch_size=ENCODE_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
        prompt="",
    )


def encode_questions(model, questions: Sequence[object]) -> np.ndarray:
    """Normalized query embeddings (with the BGE retrieval prefix)."""
    return encode(model, [str(q) for q in questions], QUERY_PREFIX)


class DenseRanker:
    """Ranks candidate pools by BGE similarity, caching chunk embeddings across calls."""

    def __init__(self, model):
        self.model = model
        self.cache: dict[str, np.ndarray] = {}

    def rank(self, pools: Sequence[dict], questions: Sequence[object]) -> list[dict]:
        """Dense context records for a batch of pool records and their questions."""
        uncached = list(dict.fromkeys(c for p in pools for c in p["pool"] if c not in self.cache))
        if uncached:
            self.cache.update(zip(uncached, encode(self.model, uncached), strict=True))
        queries = encode_questions(self.model, questions)
        return [
            dense_context_record(p, dense_ranking(dense_similarities([self.cache[c] for c in p["pool"]], q)))
            for p, q in zip(pools, queries, strict=True)
        ]


def encode_pool_tensor(model, pool_chunks: Sequence[str]):
    """Normalized embeddings of a dataset pool as a tensor on the encoder's device."""
    return model.encode(
        list(pool_chunks),
        batch_size=ENCODE_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
        prompt="",
        convert_to_tensor=True,
    )


def bge_pool_scores(model, pool_tensor, questions: Sequence[object]) -> np.ndarray:
    """Cosine of each question (rows) with each dataset-pool chunk (columns): float32 matmul, returned as float32."""
    query_emb = model.encode(
        [QUERY_PREFIX + str(q) for q in questions],
        batch_size=ENCODE_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
        prompt="",
        convert_to_tensor=True,
    )
    return (query_emb @ pool_tensor.T).float().cpu().numpy()
