"""How relevant each memory text is to the current moment.

``LexicalRelevance`` needs no model: cosine similarity over character bigrams, which works for
Chinese (no word boundaries) and English alike. It is the default and what tests use.
``KeywordRelevance`` is BM25 over whole words, also model-free: a keyword search.
``EmbeddingRelevance`` uses a multilingual sentence-transformers model when the optional
``embed`` extra is installed; RAG (#9) and query similarity (#3) can share it.
"""

from __future__ import annotations

import math
import re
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


def _words(text: str) -> list[str]:
    """Lower-case words; a CJK character is a word of its own (no word boundaries)."""
    return re.findall(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]", text.lower())


class KeywordRelevance:
    """BM25 over whole words, scaled to [0, 1]: what a keyword search of the texts ranks by.

    A word counts for more the fewer of the texts have it, so a query of a few telling words
    ("tram ticket price") finds the texts that use them, where an embedding finds texts about
    the same subject. Word weights come from the texts given, so scores are comparable within
    one call and not across calls."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return self.scores_many([query], texts)[0]

    def scores_many(self, queries: Sequence[str], texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return [[] for _ in queries]
        counts = [Counter(_words(text)) for text in texts]
        lengths = [sum(c.values()) for c in counts]
        mean = sum(lengths) / len(lengths) or 1.0
        have = Counter(word for c in counts for word in c)
        n = len(texts)
        rows: list[list[float]] = []
        for query in queries:
            idf = {
                word: math.log(1 + (n - have[word] + 0.5) / (have[word] + 0.5))
                for word in set(_words(query))
                if word in have
            }
            most = sum(idf.values()) * (self._k1 + 1)
            row: list[float] = []
            for c, length in zip(counts, lengths, strict=True):
                norm = self._k1 * (1 - self._b + self._b * length / mean)
                score = sum(w * c[x] * (self._k1 + 1) / (c[x] + norm) for x, w in idf.items())
                row.append(score / most if most else 0.0)
            rows.append(row)
        return rows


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
