"""screenpipe loader on a synthetic database shaped like screenpipe's ``frames`` table."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from screenpipe.loader import (
    Frame,
    detect_chatbot,
    parse_timestamp,
    read_frames,
    read_log,
    segment,
    to_log,
    write_log,
)
from screenpipe.summarize import summarize
from tests.fakes import FakeLLM

T0 = datetime(2026, 11, 28, 9, 0, 0)
UTC_PLUS_8 = timezone(timedelta(hours=8))


def frame(i: int, seconds: float, app: str, window: str, url: str = "", text: str = "") -> Frame:
    return Frame(i, T0 + timedelta(seconds=seconds), app, window, url, text)


def make_db(path: Path, rows: list[tuple]) -> Path:
    """Rows are (timestamp, app_name, window_name, browser_url, full_text, focused)."""
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE frames (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TIMESTAMP NOT "
        "NULL, app_name TEXT, window_name TEXT, browser_url TEXT, full_text TEXT, "
        "focused BOOLEAN DEFAULT NULL)"
    )
    con.executemany(
        "INSERT INTO frames (timestamp, app_name, window_name, browser_url, full_text, focused)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-28T01:00:00+00:00",
        "2026-11-28T01:00:00.000000Z",
        "2026-11-28 01:00:00",
        "2026-11-28 01:00:00.000 UTC",
    ],
)
def test_timestamps_become_local_wall_clock(value: str) -> None:
    assert parse_timestamp(value, UTC_PLUS_8) == datetime(2026, 11, 28, 9, 0, 0)


@pytest.mark.parametrize(
    ("app", "window", "url", "expected"),
    [
        ("Arc", "New chat", "https://chatgpt.com/c/abc", "ChatGPT"),
        ("Google Chrome", "Untitled", "https://claude.ai/new", "Claude"),
        ("Safari", "x", "gemini.google.com/app", "Gemini"),
        ("Claude", "Claude", "", "Claude"),
        ("Safari", "Planning a trip - ChatGPT", "", "ChatGPT"),
        # A page about an assistant, or a document that mentions one, is not a session.
        ("Arc", "Claude - Wikipedia", "https://en.wikipedia.org/wiki/Claude", None),
        ("Arc", "ChatGPT", "https://example.com/blog/chatgpt", None),
        ("Safari", "ChatGPT vs Claude: notes", "", None),
        ("TextEdit", "notes on ChatGPT", "", None),
        ("Arc", "x", "https://notclaude.ai/", None),
    ],
)
def test_chatbot_detection(app: str, window: str, url: str, expected: str | None) -> None:
    assert detect_chatbot(app, window, url) == expected


def test_frames_of_one_window_become_one_event_ending_where_the_next_starts() -> None:
    captures = segment(
        [
            frame(1, 0, "Code", "loader.py", text="short"),
            frame(2, 20, "Code", "loader.py", text="the longest text on screen"),
            frame(3, 60, "Arc", "New chat", "https://chatgpt.com/"),
            frame(4, 90, "Code", "loader.py"),
        ],
        "u1",
    )
    events = [c.event for c in captures]
    assert [(e.application, e.window) for e in events] == [
        ("Code", "loader.py"),
        ("Arc", "New chat"),
        ("Code", "loader.py"),
    ]
    assert [e.index for e in events] == [0, 1, 2]
    assert len({e.event_id for e in events}) == 3
    assert (events[0].start, events[0].end) == (T0, T0 + timedelta(seconds=60))
    assert events[1].end == T0 + timedelta(seconds=90)
    assert events[2].end == events[2].start  # the last event ends at its own last frame
    assert [(e.is_llm, e.llm_platform) for e in events] == [
        (False, None),
        (True, "ChatGPT"),
        (False, None),
    ]
    assert captures[0].text == "the longest text on screen"
    assert all(e.user_id == "u1" and not e.queries and not e.summary for e in events)


def test_a_long_gap_ends_the_event_at_its_last_frame_even_in_the_same_window() -> None:
    captures = segment(
        [
            frame(1, 0, "Code", "a.py"),
            frame(2, 30, "Code", "a.py"),
            frame(3, 30 + 6 * 60, "Code", "a.py"),
            frame(4, 30 + 6 * 60 + 10, "Mail", "Inbox"),
        ]
    )
    events = [c.event for c in captures]
    assert len(events) == 3
    assert events[0].end == T0 + timedelta(seconds=30)  # not stretched across the idle gap
    assert events[1].start == T0 + timedelta(seconds=30 + 6 * 60)
    assert events[1].end == events[2].start
    assert all(a.end <= b.start for a, b in zip(events, events[1:], strict=False))


def test_read_frames_keeps_focused_named_frames_in_time_order(tmp_path: Path) -> None:
    db = make_db(
        tmp_path / "db.sqlite",
        [
            ("2026-11-28T01:00:20+00:00", "Arc", "docs", "https://example.com", "page", 1),
            ("2026-11-28T01:00:00+00:00", "Code", "a.py", None, "code", None),
            ("2026-11-28T01:00:10+00:00", "Slack", "general", None, "chat", 0),  # not focused
            ("2026-11-28T01:00:15+00:00", None, "?", None, "", 1),  # no app
            ("2026-11-28T03:00:00+00:00", "Code", "b.py", None, None, 1),
        ],
    )
    frames = list(read_frames(db, tz=UTC_PLUS_8))
    assert [(f.app, f.window, f.url, f.text) for f in frames] == [
        ("Code", "a.py", "", "code"),
        ("Arc", "docs", "https://example.com", "page"),
        ("Code", "b.py", "", ""),
    ]
    assert frames[0].time == T0
    window = list(read_frames(db, start=T0, end=T0 + timedelta(hours=1), tz=UTC_PLUS_8))
    assert [f.window for f in window] == ["a.py", "docs"]


def test_read_frames_does_not_write_to_the_database(tmp_path: Path) -> None:
    db = make_db(tmp_path / "db.sqlite", [("2026-11-28T01:00:00+00:00", "Code", "a", "", "", 1)])
    before = db.read_bytes()
    list(read_frames(db, tz=UTC))
    assert db.read_bytes() == before
    with pytest.raises(FileNotFoundError):
        list(read_frames(tmp_path / "missing.sqlite"))


def test_summarize_fills_events_long_enough_to_be_an_activity() -> None:
    captures = segment(
        [
            frame(1, 0, "Code", "a.py", text="def load(): ..."),
            frame(2, 60, "Arc", "blank"),  # no text
            frame(3, 120, "Mail", "Inbox", text="hello"),
            frame(4, 123, "Code", "a.py", text="def load(): ..."),  # last event: zero length
        ]
    )
    llm = FakeLLM("  Editing a Python\nloader.  ")
    assert summarize(captures, llm) == 1
    assert [c.event.summary for c in captures] == ["Editing a Python loader.", "", "", ""]
    assert "App: Code" in llm.prompts[0] and "def load(): ..." in llm.prompts[0]
    assert "Editing a Python loader." in captures[0].event.render()


def test_log_round_trip_and_cli(tmp_path: Path) -> None:
    import typer

    from screenpipe.load import main

    db = make_db(
        tmp_path / "db.sqlite",
        [
            ("2026-11-28T01:00:00+00:00", "Code", "a.py", None, "code", 1),
            ("2026-11-28T01:01:00+00:00", "Arc", "New chat", "https://claude.ai/new", "hi", 1),
            ("2026-11-29T01:00:00+00:00", "Code", "a.py", None, "code", 1),
        ],
    )
    out = tmp_path / "out" / "me.json"
    app = typer.Typer()
    app.command()(main)
    result = CliRunner().invoke(app, ["--db", str(db), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "3 events over 2 day(s)" in result.output
    assert "chatbot sessions: 1 {'Claude': 1}" in result.output

    log = read_log(out)
    assert [e.is_llm for e in log] == [False, True, False]
    write_log(to_log(segment([frame(1, 0, "Code", "a.py")])), out)
    assert len(read_log(out)) == 1

    empty = CliRunner().invoke(app, ["--db", str(db), "--start", "2030-01-01"])
    assert empty.exit_code != 0
    missing = CliRunner().invoke(app, ["--db", str(tmp_path / "none.sqlite")])
    assert missing.exit_code != 0 and "no screenpipe database" in missing.output
