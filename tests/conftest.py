"""Shared pytest fixtures built from synthetic data only."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from tests.factories import BASE, raw_event, write_user


@pytest.fixture
def two_day_user(tmp_path: Path) -> Path:
    """User with a work pattern over two days: editing, then an LLM session, then browsing."""
    user = "p900"
    events: list[dict] = []
    t = BASE
    i = 1
    for day in range(2):
        t = BASE + timedelta(days=day)
        for _ in range(3):
            events.append(raw_event(user, i, t, 60))
            t += timedelta(seconds=70)
            i += 1
        # LLM session of two consecutive events (only the first is an onset)
        events.append(raw_event(user, i, t, 30, app="chat.exe", llm=True, queries=["how to x"]))
        t += timedelta(seconds=35)
        i += 1
        events.append(raw_event(user, i, t, 30, app="chat.exe", llm=True, queries=["and y?"]))
        t += timedelta(seconds=35)
        i += 1
        for _ in range(4):
            events.append(raw_event(user, i, t, 60, app="browser.exe", window="news"))
            t += timedelta(seconds=70)
            i += 1
    # deliberately shuffled to check that the loader sorts by time
    events.reverse()
    return write_user(tmp_path / "志愿者900.json", user, events)
