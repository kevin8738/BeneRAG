"""Shared-corpus retrieval of Appendix H.3 (Table 3): one BM25 index over the 20,879 distinct SQuAD v1.1 passages.

The shared-corpus questions are the 82,759 SQuAD v1.1 questions of the canonical split, each keeping its canonical
train / val / test label. The index is a sparse matrix of BM25Okapi term weights (k1 1.5, b 0.75, idf floor 0.25 x mean
idf, lower-cased whitespace tokens) so a batch of questions is scored with one sparse product; scores equal
``rank_bm25.BM25Okapi``. The top-3 passages are joined by blank lines and cut to a token budget of the Qwen2.5
tokenizer (Appendix H.3, also Appendix G.5): the smallest of the candidate budgets whose validation answer containment
is at least 99% of the untruncated containment, 768 tokens.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from benerag.text import normalize_answer, parse_gold_answers

SQUAD = "squad_v1"
N_SQUAD_QUESTIONS = 82_759
N_PASSAGES = 20_879
K1, B, IDF_EPSILON = 1.5, 0.75, 0.25
# The 768-token context budget is counted in Qwen2.5 tokens (Appendix H.3); tokenizer at its pinned Hub commit.
BUDGET_TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"
BUDGET_TOKENIZER_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PASSAGE_BUDGETS: tuple[int | None, ...] = (256, 384, 512, 768, 1024, 1536, 2048, None)
CONTAINMENT_KEEP = 0.99
BUDGET_TOP_K = 3
RETRIEVAL_TOP_K = 10
MATRIX_FILE = "bm25_matrix_passage.npz"
TERMS_FILE = "bm25_terms_passage.npy"
UNITS_FILE = "corpus_units_passage.parquet"
QUESTIONS_FILE = "squad_questions_passage.parquet"
RETRIEVAL_FILE = "retrieval_passage.parquet"
BUDGET_FILE = "context_budget_passage.json"


def squad_questions_and_passages(corpus: pd.DataFrame, split: Mapping[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(SQuAD questions of the canonical split in corpus order with their passage id, distinct passages in
    first-occurrence order); ``split`` maps qid -> canonical split."""
    data = corpus[corpus["dataset"].eq(SQUAD) & corpus["qid"].isin(split.keys())].reset_index(drop=True)
    data = data.assign(split=data["qid"].map(split))
    passages = data[["source_document"]].drop_duplicates().reset_index(drop=True)
    passages.insert(0, "passage_id", np.arange(len(passages), dtype=np.int32))
    mapping = dict(zip(passages["source_document"], passages["passage_id"], strict=True))
    questions = data[["qid", "split", "question", "gold_answers", "source_document"]].copy()
    questions["passage_id"] = questions["source_document"].map(mapping).astype(np.int32)
    return questions.drop(columns="source_document"), passages


def _counts(texts: Sequence[str]) -> tuple[sparse.csr_matrix, dict[str, int], np.ndarray, list[int]]:
    vocabulary: dict[str, int] = {}
    rows, cols, values, doc_freq = [], [], [], []
    doc_len = np.empty(len(texts), dtype=np.float64)
    for row, text in enumerate(texts):
        counts: dict[int, int] = {}
        tokens = text.lower().split()
        doc_len[row] = len(tokens)
        for token in tokens:
            col = vocabulary.setdefault(token, len(vocabulary))
            if col == len(doc_freq):
                doc_freq.append(0)
            counts[col] = counts.get(col, 0) + 1
        for col, count in counts.items():
            rows.append(row)
            cols.append(col)
            values.append(count)
            doc_freq[col] += 1
    matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.float64), (rows, cols)), shape=(len(texts), len(vocabulary))
    )
    return matrix, vocabulary, doc_len, doc_freq


def build_bm25_matrix(texts: Sequence[str]) -> tuple[sparse.csr_matrix, np.ndarray]:
    """(document x term BM25 weight matrix, terms in column order)."""
    matrix, vocabulary, doc_len, doc_freq = _counts(texts)
    n_docs = len(texts)
    df = np.asarray(doc_freq, dtype=np.float64)
    idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
    idf[idf < 0] = IDF_EPSILON * float(idf.mean())
    row_ids = np.repeat(np.arange(n_docs), np.diff(matrix.indptr))
    norm = K1 * (1.0 - B + B * doc_len[row_ids] / doc_len.mean())
    matrix.data = idf[matrix.indices] * matrix.data * (K1 + 1.0) / (matrix.data + norm)
    terms = np.empty(len(vocabulary), dtype=f"<U{max(map(len, vocabulary), default=1)}")
    for term, col in vocabulary.items():
        terms[col] = term
    return matrix, terms


def index_metadata(matrix: sparse.csr_matrix, terms: np.ndarray) -> dict:
    """Metadata stored next to the index: its size and the BM25 parameters."""
    return {
        "n_documents": int(matrix.shape[0]),
        "n_terms": len(terms),
        "k1": K1,
        "b": B,
        "idf_epsilon": IDF_EPSILON,
        "unit": "passage",
    }


class SharedRetriever:
    """Sparse BM25 retriever over the shared passage index."""

    def __init__(self, matrix: sparse.csr_matrix, terms: Iterable[str]):
        self.matrix = matrix.tocsr()
        self.vocabulary = {term: i for i, term in enumerate(terms)}

    @classmethod
    def load(cls, index_dir: str | Path) -> SharedRetriever:
        """Read ``bm25_matrix_passage.npz`` and ``bm25_terms_passage.npy``."""
        index_dir = Path(index_dir)
        terms = np.load(index_dir / TERMS_FILE, allow_pickle=False).tolist()
        return cls(sparse.load_npz(index_dir / MATRIX_FILE), terms)

    def query_matrix(self, questions: Sequence[str]) -> sparse.csr_matrix:
        """Term counts of each question over the index vocabulary (unknown tokens dropped)."""
        rows, cols, vals = [], [], []
        for row, question in enumerate(questions):
            counts: dict[int, int] = {}
            for token in str(question).lower().split():
                col = self.vocabulary.get(token)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            rows += [row] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        return sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(len(questions), self.matrix.shape[1])
        )

    def scores(self, questions: Sequence[str]) -> np.ndarray:
        """Dense (questions x passages) BM25 scores."""
        return (self.query_matrix(questions) @ self.matrix.T).toarray()

    def search_many(self, questions: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        """Top-k (passage id, score) per question, by descending score then ascending id."""
        if k <= 0:
            return [[] for _ in questions]
        k = min(k, self.matrix.shape[0])
        out = []
        for row in self.scores(questions):
            candidates = np.arange(len(row)) if k == len(row) else np.argpartition(-row, k - 1)[:k]
            ids = candidates[np.lexsort((candidates, -row[candidates]))]
            out.append([(int(i), float(row[i])) for i in ids])
        return out

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        """Top-k (passage id, score) of one question."""
        return self.search_many([question], k)[0]


def retrieve_questions(
    retriever: SharedRetriever, questions: pd.DataFrame, k: int = RETRIEVAL_TOP_K, batch: int = 2048
) -> pd.DataFrame:
    """Top-k passage ids and scores of every question (``qid``, ``split``, ``passage_ids``, ``scores``), in order."""
    ids, scores = [], []
    texts = questions["question"].tolist()
    for start in range(0, len(texts), batch):
        for hits in retriever.search_many(texts[start : start + batch], k):
            ids.append(np.array([i for i, _ in hits], dtype=np.int64))
            scores.append(np.array([s for _, s in hits], dtype=np.float64))
    return pd.DataFrame(
        {
            "qid": questions["qid"].to_numpy(),
            "split": questions["split"].to_numpy(),
            "passage_ids": ids,
            "scores": scores,
        }
    )


def retrieval_statistics(
    questions: pd.DataFrame, retrieval: pd.DataFrame, units: np.ndarray, ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    """Passage Recall@k (the question's own passage among the top k) and untruncated top-3 answer containment on the
    test questions (Appendix H.3)."""
    rows = questions.merge(retrieval[["qid", "passage_ids"]], on="qid", validate="one_to_one")
    test = rows[rows["split"].eq("test")]
    out: dict[str, float] = {"n": len(test)}
    for k in ks:
        out[f"passage_recall@{k}"] = float(
            np.mean([g in set(ids[:k]) for g, ids in zip(test["passage_id"], test["passage_ids"], strict=True)])
        )
    out[f"answer_containment@{BUDGET_TOP_K}"] = float(
        np.mean(
            [
                contains_gold("\n\n".join(units[list(ids[:BUDGET_TOP_K])]), gold)
                for gold, ids in zip(test["gold_answers"], test["passage_ids"], strict=True)
            ]
        )
    )
    return out


def budget_context(texts: Sequence[str], tokenizer, budget: int | None) -> tuple[str, int]:
    """Passages joined by blank lines, cut to ``budget`` tokenizer tokens (decoded back to text)."""
    context = "\n\n".join(map(str, texts))
    token_ids = tokenizer.encode(context, add_special_tokens=False)
    if budget is not None:
        token_ids = token_ids[:budget]
        context = tokenizer.decode(token_ids, skip_special_tokens=True)
    return context, len(token_ids)


def load_passages(index_dir: str | Path) -> np.ndarray:
    """Passage texts indexed by passage id."""
    return pd.read_parquet(Path(index_dir) / UNITS_FILE, columns=["text"])["text"].to_numpy()


def load_retrieval(index_dir: str | Path) -> pd.DataFrame:
    """Cached retrieval per question (``qid``, ``split``, ``passage_ids``, ``scores``), indexed by qid."""
    frame = pd.read_parquet(Path(index_dir) / RETRIEVAL_FILE)
    frame["qid"] = frame["qid"].astype(str)
    return frame.set_index("qid")


def context_budget(index_dir: str | Path) -> int:
    """Chosen context budget in budget-tokenizer tokens."""
    return int(json.loads((Path(index_dir) / BUDGET_FILE).read_text(encoding="utf-8"))["chosen_budget"])


def contains_gold(context: str, gold_answers: object) -> bool:
    """Whether some non-empty normalized gold alias occurs as a contiguous token run of the context."""
    tokens = normalize_answer(context).split()
    golds = [normalize_answer(g).split() for g in parse_gold_answers(gold_answers) if str(g).strip()]
    return any(any(tokens[i : i + len(g)] == g for i in range(len(tokens) - len(g) + 1)) for g in golds if g)


def containment_table(
    rows: pd.DataFrame, units: np.ndarray, tokenizer, budgets: Sequence[int | None] = PASSAGE_BUDGETS
) -> dict[str, dict[str, float]]:
    """Answer containment and mean context length per budget (``rows`` has ``passage_ids`` and ``gold_answers``)."""
    report = {}
    for budget in budgets:
        contains, lengths = [], []
        for passage_ids, gold in zip(rows["passage_ids"], rows["gold_answers"], strict=True):
            texts = units[np.asarray(passage_ids[:BUDGET_TOP_K], dtype=int)].tolist()
            context, length = budget_context(texts, tokenizer, budget)
            contains.append(contains_gold(context, gold))
            lengths.append(length)
        report["none" if budget is None else str(budget)] = {
            "answer_containment": float(np.mean(contains)),
            "mean_actual_context_tokens": float(np.mean(lengths)),
        }
    return report


def choose_budget(
    val_report: dict[str, dict[str, float]],
    budgets: Sequence[int | None] = PASSAGE_BUDGETS,
    keep: float = CONTAINMENT_KEEP,
) -> tuple[int, float]:
    """(smallest finite budget with containment >= keep x unbounded containment, the threshold)."""
    threshold = keep * val_report["none"]["answer_containment"]
    chosen = next(b for b in budgets if b is not None and val_report[str(b)]["answer_containment"] >= threshold)
    return chosen, threshold
