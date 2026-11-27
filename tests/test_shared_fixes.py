"""Causality for events still running at a decision, memory failure reporting, the token ruler,
and one embedding-model load across worker threads."""

from __future__ import annotations

import threading
import time
from collections import Counter
from datetime import datetime, timedelta

from harness.run import memory_failures
from harness.runner import RunConfig, replay_user
from memory import relevance
from memory.base import DecisionContext, approx_tokens
from pab.loader import Event, Screen, UserLog
from pab.samples import DecisionSample
from tests.fakes import FakeLLM

T0 = datetime(2025, 12, 1, 9, 0, 0)


def _event(i: int, start_min: float, end_min: float, summary: str) -> Event:
    return Event(
        event_id=f"u_{i}",
        user_id="u",
        index=i,
        start=T0 + timedelta(minutes=start_min),
        end=T0 + timedelta(minutes=end_min),
        is_llm=False,
        summary=summary,
        screens=[Screen(application="editor.exe", window="notes.txt")],
    )


class _Recorder:
    name = "recorder"

    def __init__(self) -> None:
        self.observed: list[str] = []
        self.recent: list[list[str]] = []

    def observe(self, event: Event) -> None:
        self.observed.append(event.summary)

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        self.recent.append([e.summary for e in ctx.recent])
        return ""

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        pass


def test_event_still_running_at_the_decision_is_hidden_until_it_ends() -> None:
    # "long" starts inside both windows but ends 2 minutes after the first decision.
    events = [
        _event(0, 0, 1, "done before"),
        _event(1, 4, 7, "long"),
        _event(2, 7, 8, "after long"),
    ]
    log = UserLog(user_id="u", events=events)
    first, second = T0 + timedelta(minutes=5), T0 + timedelta(minutes=8.5)
    samples = [
        DecisionSample(
            sample_id=f"s{k}",
            user_id="u",
            time=t,
            target_event_id="x",
            need_help=False,
            split="eval",
            day_index=0,
            context_app="editor.exe",
        )
        for k, t in enumerate((first, second))
    ]
    memory = _Recorder()
    llm = FakeLLM()
    replay_user(log, samples, memory, llm, RunConfig())

    assert memory.recent[0] == ["done before"]
    assert "long" not in llm.prompts[0]
    assert memory.recent[1] == ["long", "after long"]
    assert memory.observed == ["done before", "long", "after long"]


def test_memory_failures_sum_across_users_and_skip_modules_without_them() -> None:
    class WithFailures:
        def __init__(self, **counts: int) -> None:
            self.failures = Counter(counts)

    class Plain:
        pass

    mods = [WithFailures(extract=2), WithFailures(extract=1, sleep=1), Plain()]
    assert memory_failures(mods) == {"extract": 3, "sleep": 1}
    assert memory_failures([Plain()]) == {}


def test_fullwidth_punctuation_and_rare_ideographs_count_as_cjk() -> None:
    assert approx_tokens("，：！（）") == 5
    assert approx_tokens("㐀") == 1  # Ext A
    assert approx_tokens("𠀀") == 1  # Ext B
    assert approx_tokens("abcd" * 10) == 10


def test_embedding_model_loads_once_across_threads(monkeypatch) -> None:
    loads: list[str] = []

    def slow_load(name: str) -> object:
        loads.append(name)
        time.sleep(0.05)
        return object()

    cached = relevance.lru_cache(maxsize=2)(slow_load)
    monkeypatch.setattr(relevance, "_load_uncached", cached)
    results: list[object] = []
    threads = [
        threading.Thread(target=lambda: results.append(relevance._load("m"))) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == ["m"]
    assert len({id(r) for r in results}) == 1
