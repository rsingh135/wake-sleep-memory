"""R-ga: Generative Agents retrieval (recency + importance + relevance), on synthetic events."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from harness.llm import SLEEP_MODEL, Completion, Usage
from harness.runner import RunConfig, replay_user
from memory.base import DecisionContext, approx_tokens
from memory.baselines.genagents import GenAgentsMemory
from memory.registry import CONDITIONS
from memory.relevance import EmbeddingRelevance, LexicalRelevance
from pab.loader import Event, Screen, load_user
from pab.samples import SampleConfig, build_user_samples
from tests.fakes import FakeLLM

T0 = datetime(2025, 12, 1, 9, 0, 0)


class ImportanceLLM(FakeLLM):
    """Scores each note 10 if it mentions "important", else 1; other calls get a decision."""

    def __init__(self) -> None:
        super().__init__()
        self.importance_calls: list[tuple[str, str]] = []  # (model, prompt)

    def complete(self, *, model: str, system: str, prompt: str, tag: str = "", **kw: Any):
        if tag != "importance":
            return super().complete(model=model, system=system, prompt=prompt, **kw)
        self.importance_calls.append((model, prompt))
        notes = re.findall(r"^\[(\S+)\] (.*)$", prompt, flags=re.M)
        scores = [{"id": i, "score": 10 if "important" in t else 1} for i, t in notes]
        return Completion(text=json.dumps({"scores": scores}), model=model, usage=Usage())


def ev(i: int, summary: str = "", app: str = "editor.exe", minutes: float | None = None) -> Event:
    start = T0 + timedelta(minutes=i if minutes is None else minutes)
    return Event(
        event_id=f"u_{i}",
        user_id="u",
        index=i,
        start=start,
        end=start + timedelta(seconds=50),
        is_llm=False,
        summary=summary or f"step {i}",
        screens=[Screen(application=app, window="w")],
    )


def ctx_at(minutes: float, *recent: Event) -> DecisionContext:
    now = T0 + timedelta(minutes=minutes)
    return DecisionContext("u", now, list(recent) or [ev(9999, minutes=minutes - 1)])


def memory_with(*events: Event, batch_size: int = 1) -> tuple[GenAgentsMemory, ImportanceLLM]:
    llm = ImportanceLLM()
    memory = GenAgentsMemory(llm, relevance=LexicalRelevance(), batch_size=batch_size, top_k=1)
    for e in events:
        memory.observe(e)
    return memory, llm


def test_events_are_scored_in_batches_with_cs_rubric_and_model() -> None:
    memory, llm = memory_with(*[ev(i) for i in range(5)], batch_size=2)
    assert len(llm.importance_calls) == 2  # two full batches; the fifth event waits
    assert all(model == SLEEP_MODEL for model, _ in llm.importance_calls)
    assert [m.importance is not None for m in memory.items] == [True] * 4 + [False]


class Flat:
    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [0.3] * len(texts)


def test_recall_prefers_the_important_memory_when_all_else_is_equal() -> None:
    llm = ImportanceLLM()
    memory = GenAgentsMemory(llm, relevance=Flat(), batch_size=1, top_k=1)
    memory.observe(ev(1, "a dull note", minutes=5))
    memory.observe(ev(2, "an important note", minutes=5))  # same time: same recency
    assert memory.recall(ctx_at(600), 1000) == memory.items[1].text


def test_recall_prefers_the_relevant_memory() -> None:
    memory, _ = memory_with(
        ev(1, "spreadsheet budget formulas", minutes=5), ev(2, "quarterly report draft", minutes=5)
    )
    text = memory.recall(ctx_at(600, ev(599, "quarterly report draft")), 1000)
    assert text == memory.items[1].text


def test_recency_decays_per_hour_and_retrieval_refreshes_it() -> None:
    memory, _ = memory_with(ev(1, "note x", minutes=0), ev(2, "note x", minutes=60 * 24))
    old, new = memory.items
    later = T0 + timedelta(hours=48)
    assert memory.recency(old, later) == 0.995**48
    # same relevance and importance: the newer one wins, and retrieving it refreshes it
    assert memory.recall(DecisionContext("u", later, [ev(9998, "note x")]), 1000) == new.text
    assert memory.recency(new, later + timedelta(hours=1)) == 0.995
    assert memory.recency(old, later + timedelta(hours=1)) == 0.995**49


def test_recall_skips_events_in_the_recent_window_and_fits_budget() -> None:
    llm = ImportanceLLM()
    memory = GenAgentsMemory(llm, relevance=LexicalRelevance(), batch_size=1, top_k=50)
    for i in range(30):
        memory.observe(ev(i, "same words " + "z" * 80))
    text = memory.recall(ctx_at(30, ev(28, "same words"), ev(29, "same words")), 60)
    assert text and approx_tokens(text) <= 60
    allowed = {m.text for m in memory.items[:28]}  # events from minute 28 on are in the window
    assert set(text.splitlines()) <= allowed


def test_unscored_memories_count_as_middling_importance() -> None:
    memory, llm = memory_with(ev(1, "an important x"), ev(2, "dull x"), batch_size=50)
    assert llm.importance_calls == []
    assert memory.importance(memory.items[0]) == 0.5


def test_sleep_forgets_nothing() -> None:
    memory, _ = memory_with(*[ev(i, "x" * 200) for i in range(20)])
    before = len(memory.items)
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=10)
    assert len(memory.items) == before


def test_registered_as_genagents_with_embeddings() -> None:
    memory = CONDITIONS["genagents"]("u", FakeLLM())
    assert memory.name == "genagents"
    assert isinstance(memory._relevance, EmbeddingRelevance)


def test_genagents_runs_through_the_harness(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    llm = ImportanceLLM()
    memory = GenAgentsMemory(llm, relevance=LexicalRelevance(), batch_size=4)
    records = replay_user(log, samples, memory, llm, RunConfig())
    assert len(records) == len(samples)
    assert llm.importance_calls
