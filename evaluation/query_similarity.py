"""How close ``predicted_query`` is to what the user actually typed (#3).

The paper's code has no such metric, so we define it: cosine similarity of multilingual
sentence embeddings (most text is Chinese) between the agent's predicted query and the user's
typed query, on true positives whose real query was typed, i.e. whose intent label comes from
the ``query`` source. An empty prediction scores 0. Embeddings are cached on disk per model,
so re-scoring a run costs nothing.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from harness.runner import DecisionRecord

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

Encode = Callable[[list[str]], list[list[float]]]


class QuerySimilarity(BaseModel):
    n: int
    mean: float | None
    median: float | None
    model: str


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dot / norm if norm else 0.0


def query_similarity(
    records: Sequence[DecisionRecord], encode: Encode, model: str
) -> QuerySimilarity:
    pairs = [
        (r.decision.predicted_query.strip(), r.query_true)
        for r in records
        if r.need_help_true and r.decision.need_help and r.query_true
    ]
    texts = sorted({t for pair in pairs for t in pair if t})
    vectors = dict(zip(texts, encode(texts), strict=True)) if texts else {}
    scores = [_cosine(vectors[p], vectors[q]) if p else 0.0 for p, q in pairs]
    return QuerySimilarity(
        n=len(scores),
        mean=statistics.fmean(scores) if scores else None,
        median=statistics.median(scores) if scores else None,
        model=model,
    )


def _load_sentence_transformer(name: str) -> Any:  # pragma: no cover - needs the model download
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


class EmbeddingCache:
    """Text -> normalized embedding, stored in SQLite and keyed by model name."""

    def __init__(
        self,
        path: Path,
        model: str = DEFAULT_MODEL,
        load: Callable[[str], Any] = _load_sentence_transformer,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._load = load
        self._encoder: Any = None
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS emb (model TEXT, text TEXT, vec TEXT, "
            "PRIMARY KEY (model, text))"
        )

    def _get(self, text: str) -> list[float] | None:
        row = self._db.execute(
            "SELECT vec FROM emb WHERE model = ? AND text = ?", (self.model, text)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def encode(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._get(t) is None]
        if missing:
            if self._encoder is None:
                self._encoder = self._load(self.model)
            vectors = self._encoder.encode(missing, normalize_embeddings=True)
            self._db.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
                [
                    (self.model, t, json.dumps([float(x) for x in v]))
                    for t, v in zip(missing, vectors, strict=True)
                ],
            )
            self._db.commit()
        return [self._get(t) for t in texts]  # type: ignore[misc]


def read_query_similarity(
    records: Sequence[DecisionRecord], cache_path: Path, model: str = DEFAULT_MODEL
) -> QuerySimilarity | None:
    """None when the ``embed`` extra (sentence-transformers) is not installed."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return None
    return query_similarity(records, EmbeddingCache(cache_path, model).encode, model)
