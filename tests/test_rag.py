"""R-rag: top-k past events by relevance to the current context, on synthetic events."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from harness.runner import RunConfig, replay_user
from memory import relevance as relevance_module
from memory.base import DecisionContext, approx_tokens
from memory.baselines.rag import RagMemory
from memory.registry import CONDITIONS
from memory.relevance import EmbeddingRelevance, LexicalRelevance
from pab.loader import Event, Screen, load_user
from pab.samples import SampleConfig, build_user_samples
from tests.fakes import FakeLLM

T0 = datetime(2025, 12, 1, 9, 0, 0)


def ev(i: int, app: str = "editor.exe", window: str = "notes.txt", summary: str = "") -> Event:
    start = T0 + timedelta(minutes=i)
    return Event(
        event_id=f"u_{i}",
        user_id="u",
        index=i,
        start=start,
        end=start + timedelta(seconds=50),
        is_llm=False,
        summary=summary or f"step {i}",
        screens=[Screen(application=app, window=window)],
    )


def ctx_for(*recent: Event) -> DecisionContext:
    return DecisionContext("u", recent[-1].end + timedelta(seconds=1), list(recent))


class FlatRelevance:
    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [0.5] * len(texts)


def stocked(*events: Event, **kwargs) -> RagMemory:
    memory = RagMemory(relevance=LexicalRelevance(), **kwargs)
    for e in events:
        memory.observe(e)
    return memory


def test_recall_returns_the_most_relevant_past_events() -> None:
    history = [
        ev(1, app="excel.exe", window="budget.xlsx", summary="fills budget table"),
        ev(2, app="wps.exe", window="report.docx", summary="drafts quarterly report"),
        ev(3, app="browser.exe", window="news", summary="reads news"),
        ev(4, app="wps.exe", window="report.docx", summary="edits quarterly report"),
    ]
    memory = stocked(*history, top_k=2)
    now = ev(60, app="wps.exe", window="report.docx", summary="writes quarterly report")
    lines = memory.recall(ctx_for(now), 1000).splitlines()
    assert len(lines) == 2
    assert all("quarterly report" in ln for ln in lines)


def test_recall_lists_picked_events_in_time_order() -> None:
    history = [
        ev(1, summary="alpha beta gamma"),
        ev(2, summary="unrelated"),
        ev(3, summary="alpha beta gamma delta"),
    ]
    memory = stocked(*history, top_k=2)
    lines = memory.recall(ctx_for(ev(60, summary="alpha beta gamma delta")), 1000).splitlines()
    assert lines == [history[0].render(), history[2].render()]


def test_recall_skips_events_already_in_the_recent_window() -> None:
    old = ev(1, summary="quarterly report")
    in_window = ev(58, summary="quarterly report")
    memory = stocked(old, in_window, top_k=5)
    text = memory.recall(ctx_for(in_window, ev(59, summary="quarterly report")), 1000)
    assert text.splitlines() == [old.render()]


def test_recall_fits_the_budget() -> None:
    memory = stocked(*[ev(i, summary="same words " + "z" * 80) for i in range(30)], top_k=30)
    text = memory.recall(ctx_for(ev(100, summary="same words")), budget_tokens=60)
    assert text and approx_tokens(text) <= 60


def test_a_line_too_long_for_the_budget_is_skipped_not_truncated() -> None:
    long, short = ev(1, summary="z" * 800), ev(2, summary="quarterly report")
    memory = RagMemory(relevance=FlatRelevance())  # a tie: the long, older line ranks first
    memory.observe(long)
    memory.observe(short)
    budget = approx_tokens(short.render()) + 1
    assert memory.recall(ctx_for(ev(60)), budget) == short.render()


def test_five_events_are_recalled_by_default_and_ties_go_to_the_oldest() -> None:
    same = [ev(i, summary="quarterly report") for i in range(8)]
    memory = RagMemory(relevance=FlatRelevance())
    for e in same:
        memory.observe(e)
    lines = memory.recall(ctx_for(ev(60)), 1000).splitlines()
    assert lines == [e.render() for e in same[:5]]


def test_recall_with_no_history_is_empty() -> None:
    assert RagMemory(relevance=LexicalRelevance()).recall(ctx_for(ev(1)), 1000) == ""


def test_sleep_drops_the_oldest_lines_until_the_store_fits() -> None:
    events = [ev(i, summary=f"quarterly report part {i}") for i in range(6)]
    memory = stocked(*events, top_k=6)
    cost = approx_tokens(events[-1].render()) + 1
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=2 * cost)
    assert memory.store_tokens <= 2 * cost
    text = memory.recall(ctx_for(ev(60, summary="quarterly report")), 1000)
    assert text.splitlines() == [events[4].render(), events[5].render()]


def test_sleep_keeps_everything_that_fits() -> None:
    events = [ev(i) for i in range(3)]
    memory = stocked(*events, top_k=3)
    before = memory.store_tokens
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=before)
    assert memory.store_tokens == before
    assert len(memory.recall(ctx_for(ev(60)), 1000).splitlines()) == 3


def test_stats_say_whether_the_budget_bound() -> None:
    memory = stocked(*[ev(i) for i in range(4)])
    peak = memory.store_tokens
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=peak)
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=peak // 2)
    assert memory.stats["sleeps"] == 2
    assert memory.stats["sleeps_over_budget"] == 1
    assert memory.stats["items_cut"] == 2
    assert memory.stats["peak_store_tokens"] == peak


def test_events_are_matched_on_their_rendered_line() -> None:
    # The AI request is only in the rendered line, not in the app, window or summary.
    asked = ev(1, app="chat.exe", window="chat", summary="chat")
    asked.queries = ["translate the abstract"]
    memory = stocked(asked, ev(2, summary="reads news"), top_k=1)
    now = ctx_for(ev(60, app="x", window="y", summary="translate the abstract"))
    assert memory.recall(now, 1000) == asked.render()


def test_an_explicit_question_is_the_query() -> None:
    wanted = ev(1, summary="books a flight to Lisbon")
    memory = stocked(wanted, ev(2, summary="reads news"), top_k=1)
    ctx = DecisionContext("u", T0 + timedelta(days=1), [], query="flight to Lisbon")
    assert memory.recall(ctx, 1000) == wanted.render()


def test_registered_as_rag_with_embeddings() -> None:
    memory = CONDITIONS["rag"]("u", FakeLLM())
    assert memory.name == "rag"
    assert isinstance(memory._relevance, EmbeddingRelevance)  # model loads lazily, not here


def test_rag_runs_through_the_harness(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    llm = FakeLLM()
    records = replay_user(log, samples, RagMemory(relevance=LexicalRelevance()), llm, RunConfig())
    assert len(records) == len(samples)
    assert any(r.memory_tokens > 0 for r in records)


# --- embedding cache: each text is encoded once, not at every decision ---------------------


class Vec:
    """Just enough of a vector for ``a @ b`` (numpy only comes with the embed extra)."""

    def __init__(self, *xs: float) -> None:
        norm = sum(x * x for x in xs) ** 0.5
        self.xs = [x / norm for x in xs]

    def __matmul__(self, other: Vec) -> float:
        return sum(a * b for a, b in zip(self.xs, other.xs, strict=True))


class CountingModel:
    def __init__(self) -> None:
        self.encoded: list[str] = []
        self.names: list[str] = []

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = False) -> list[Vec]:
        assert normalize_embeddings  # cosine similarity is a dot product only then
        self.encoded.extend(texts)
        return [Vec(len(t), 1.0) for t in texts]


@pytest.fixture
def counting_model(monkeypatch: pytest.MonkeyPatch) -> CountingModel:
    model = CountingModel()
    monkeypatch.setattr(relevance_module, "_load", lambda name: model.names.append(name) or model)
    return model


def test_embedding_relevance_encodes_each_text_once(counting_model: CountingModel) -> None:
    rel = EmbeddingRelevance()
    first = rel.scores("query", ["a", "bb"])
    second = rel.scores("query", ["a", "bb", "ccc"])
    assert counting_model.encoded == ["query", "a", "bb", "ccc"]
    assert set(counting_model.names) == {
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    }
    assert second[:2] == pytest.approx(first)
    assert all(0.0 <= s <= 1.0 for s in second)


def test_each_line_of_a_query_counts_however_long_the_query(counting_model: CountingModel) -> None:
    # The encoder reads 128 tokens, and a window of events is longer: one text for the whole
    # window would be cut to its oldest events, leaving out what the person is doing now.
    rel = EmbeddingRelevance()
    text = "t" * 9
    old, now = rel.scores("a", [text])[0], rel.scores("bbbbbb", [text])[0]
    assert rel.scores("a\nbbbbbb", [text])[0] == pytest.approx((old + now) / 2)
    assert "a\nbbbbbb" not in counting_model.encoded
