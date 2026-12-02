"""How relevant each memory text is to the current moment.

``LexicalRelevance`` needs no model: cosine similarity over character bigrams, which works for
Chinese (no word boundaries) and English alike. It is the default and what tests use.
``EmbeddingRelevance`` uses a multilingual sentence-transformers model when the optional
``embed`` extra is installed; RAG (#9) and query similarity (#3) can share it.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol


class Relevance(Protocol):
    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        """Similarity of each text to ``query``, in [0, 1]."""


def _bigrams(text: str) -> Counter[str]:
    s = "".join(ch.lower() for ch in text if ch.isalnum())
    return Counter(s[i : i + 2] for i in range(len(s) - 1)) if len(s) > 1 else Counter(s)


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))


class LexicalRelevance:
    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        q = _bigrams(query)
        return [_cosine(q, _bigrams(t)) for t in texts]


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingRelevance:
    """Cosine similarity of multilingual sentence embeddings, clipped to [0, 1]."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        model = _load(self.model_name)
        vecs = model.encode([query, *texts], normalize_embeddings=True)
        q, rest = vecs[0], vecs[1:]
        return [max(0.0, float(v @ q)) for v in rest]

    def scores_many(self, queries: Sequence[str], texts: Sequence[str]) -> list[list[float]]:
        """:meth:`scores` for several queries, embedding the texts once."""
        if not texts or not queries:
            return [[] for _ in queries]
        model = _load(self.model_name)
        vecs = model.encode([*queries, *texts], normalize_embeddings=True)
        qs, rest = vecs[: len(queries)], vecs[len(queries) :]
        return [[max(0.0, float(v @ q)) for v in rest] for q in qs]


def scores_many(
    relevance: Relevance, queries: Sequence[str], texts: Sequence[str]
) -> list[list[float]]:
    """One list of scores per query. Uses the scorer's own ``scores_many`` when it has one
    (an embedding scorer then embeds the texts once), else scores query by query."""
    many = getattr(relevance, "scores_many", None)
    if many is not None:
        return many(queries, texts)
    return [relevance.scores(query, texts) for query in queries]


_LOAD_LOCK = threading.Lock()


def _load(name: str):
    """One model instance per name, loaded once even when worker threads ask at the same time
    (``lru_cache`` alone lets concurrent first calls each load the ~470 MB model)."""
    with _LOAD_LOCK:
        return _load_uncached(name)


@lru_cache(maxsize=2)
def _load_uncached(name: str):  # pragma: no cover - needs the optional model download
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)
