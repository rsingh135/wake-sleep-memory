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
from typing import Any, Protocol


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
    """Cosine similarity of multilingual sentence embeddings, clipped to [0, 1].

    The encoder reads only the first 128 tokens of a text. A query made of several lines (the
    events of the recent window, oldest first) is often longer than that, so each line is
    embedded on its own and the similarities are averaged: as one text, the newest events would
    be cut off. A stored text past the limit is matched on its start.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._cache: dict[str, Any] = {}  # text -> embedding; RAG re-scores the same history

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        lines = [line for line in query.splitlines() if line.strip()] or [query]
        new = list(dict.fromkeys(t for t in [*lines, *texts] if t not in self._cache))
        if new:
            model = _load(self.model_name)
            self._cache.update(zip(new, model.encode(new, normalize_embeddings=True), strict=True))
        queries = [self._cache[line] for line in lines]
        return [
            max(0.0, sum(float(self._cache[t] @ q) for q in queries) / len(queries)) for t in texts
        ]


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
