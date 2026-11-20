"""Query similarity (#3): predicted_query vs the typed query, with a fake embedding model."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.query_similarity import EmbeddingCache, QuerySimilarity, query_similarity
from evaluation.report import format_report, summarize
from harness.agent import Decision
from harness.llm import Usage
from harness.runner import DecisionRecord


def record(i: int, truth: bool, said: bool, query: str | None, predicted: str) -> DecisionRecord:
    return DecisionRecord(
        sample_id=f"s{i}",
        user_id="u",
        condition="c",
        need_help_true=truth,
        query_true=query,
        decision=Decision(need_help=said, intent="x", predicted_query=predicted, confidence=0.5),
        memory_tokens=0,
        usage=Usage(),
        from_cache=False,
    )


VECTORS = {"translate this": [1.0, 0.0], "translate it": [0.6, 0.8], "fix my code": [0.0, 1.0]}


def encode(texts: list[str]) -> list[list[float]]:
    return [VECTORS[t] for t in texts]


def test_scores_true_positives_that_have_a_typed_query() -> None:
    records = [
        record(1, True, True, "translate this", "translate this"),  # 1.0
        record(2, True, True, "translate this", "translate it"),  # 0.6
        record(3, True, True, "translate this", "fix my code"),  # 0.0
        record(4, True, False, "translate this", "translate this"),  # missed: not scored
        record(5, False, True, None, "translate this"),  # false alarm: not scored
        record(6, True, True, None, "translate this"),  # no typed query: not scored
    ]
    sim = query_similarity(records, encode, model="fake")
    assert sim.n == 3
    assert sim.mean == pytest.approx(1.6 / 3)
    assert sim.median == pytest.approx(0.6)
    assert sim.model == "fake"


def test_an_empty_prediction_scores_zero() -> None:
    sim = query_similarity([record(1, True, True, "translate this", "  ")], encode, model="fake")
    assert (sim.n, sim.mean) == (1, 0.0)


def test_nothing_to_score() -> None:
    sim = query_similarity([record(1, False, False, None, "")], encode, model="fake")
    assert (sim.n, sim.mean, sim.median) == (0, None, None)


class CountingModel:
    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        self.encoded.extend(texts)
        return [[float(len(t)), 1.0] for t in texts]


def test_embeddings_are_cached_on_disk_per_model(tmp_path: Path) -> None:
    model = CountingModel()
    cache = EmbeddingCache(tmp_path / "emb.sqlite", "m1", load=lambda name: model)
    first = cache.encode(["a", "bb", "a"])
    assert model.encoded == ["a", "bb"]
    again = EmbeddingCache(tmp_path / "emb.sqlite", "m1", load=lambda name: model)
    assert again.encode(["bb", "a"]) == [first[1], first[0]]
    assert model.encoded == ["a", "bb"]  # served from disk
    EmbeddingCache(tmp_path / "emb.sqlite", "m2", load=lambda name: model).encode(["a"])
    assert model.encoded == ["a", "bb", "a"]  # another model is another cache


def test_report_prints_a_query_similarity_line() -> None:
    records = [record(1, True, True, "translate this", "translate it")]
    rep = summarize(records, {}, query_sim=QuerySimilarity(n=1, mean=0.6, median=0.6, model="m"))
    assert "query similarity  mean 0.600  median 0.600  (n=1 true positives, m)" in (
        format_report(rep)
    )
    assert "query similarity  n/a" in format_report(summarize(records, {}))
