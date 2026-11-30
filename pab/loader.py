"""Load ProAgentBench participant logs into typed, time-ordered event streams.

Each participant file (``志愿者N.json``) holds ``metadata`` and a list of ``events``. An event
is one stretch of activity in an app/window; LLM-usage events also carry the user's queries.

Only fields an observer of the screen could plausibly see are exposed to agents (see
:meth:`Event.render`). Pipeline-internal fields such as ``detailed_description`` are kept
for analysis but never rendered, because they were written by an LLM that knew the labels.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

PARTICIPANT_FILE = re.compile(r"志愿者(\d+)\.json$")


class Screen(BaseModel):
    """One screenshot record inside an event."""

    application: str = ""
    window: str = ""
    timestamp: datetime | None = None
    is_sensitive: bool = False


class Event(BaseModel):
    """One contiguous activity segment for a participant."""

    event_id: str
    user_id: str
    index: int
    start: datetime
    end: datetime
    is_llm: bool
    llm_platform: str | None = None
    summary: str = ""
    detailed_description: str = ""
    screens: list[Screen] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    # Ground-truth only (used to label intent); never rendered to agents.
    conversation: str = ""
    responses: list[str] = Field(default_factory=list)

    @property
    def application(self) -> str:
        return self.screens[0].application if self.screens else ""

    @property
    def window(self) -> str:
        return self.screens[0].window if self.screens else ""

    @property
    def query_text(self) -> str:
        """What memory is matched against when this event is the current activity."""
        return f"{self.application} {self.window} {self.summary}"

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds())

    @property
    def day(self) -> str:
        return self.start.date().isoformat()

    def render(self, *, include_queries: bool = True) -> str:
        """Agent-visible one-line view: time span, app, window, short summary, LLM queries."""
        span = f"{self.start:%m-%d %H:%M:%S}–{self.end:%H:%M:%S}"
        parts = [span, self.application or "?", self.window or "?"]
        if self.summary:
            parts.append(self.summary)
        line = " | ".join(parts)
        if include_queries and self.queries:
            line += " | asked AI: " + " / ".join(q.strip() for q in self.queries if q.strip())
        return line


class UserLog(BaseModel):
    """All events for one participant, sorted by start time."""

    user_id: str
    events: list[Event]

    @property
    def days(self) -> list[str]:
        return sorted({e.day for e in self.events})

    def __iter__(self) -> Iterator[Event]:  # type: ignore[override]
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _parse_event(raw: dict) -> Event:
    conversation = raw.get("conversation") or {}
    screens = [
        Screen(
            application=c.get("application") or "",
            window=c.get("window") or "",
            timestamp=_parse_time(c["timestamp"]) if c.get("timestamp") else None,
            is_sensitive=bool(c.get("is_sensitive")),
        )
        for c in raw.get("content") or []
    ]
    start = _parse_time(raw["start_time"])
    # A handful of events (4 of ~28.5k) have no end_time; fall back to the last screenshot.
    if raw.get("end_time"):
        end = _parse_time(raw["end_time"])
    else:
        end = max((s.timestamp for s in screens if s.timestamp), default=start)
    return Event(
        event_id=raw["event_id"],
        user_id=raw["user_id"],
        index=raw["index"],
        start=start,
        end=end,
        is_llm=bool(raw.get("is_llm_event")),
        llm_platform=raw.get("llm_platform") or None,
        summary=raw.get("event_summary") or "",
        detailed_description=raw.get("detailed_description") or "",
        screens=screens,
        queries=[q for q in conversation.get("user_queries") or [] if q],
        conversation=conversation.get("full_conversation") or "",
        responses=[r for r in conversation.get("llm_responses") or [] if r],
    )


def load_user(path: Path) -> UserLog:
    """Load one participant file into a time-sorted :class:`UserLog`."""
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    events = sorted((_parse_event(e) for e in payload["events"]), key=lambda e: (e.start, e.index))
    user_id = payload["metadata"]["participant_id"]
    return UserLog(user_id=user_id, events=events)


def participant_files(data_dir: Path) -> list[Path]:
    """Participant JSON files in ``data_dir`` ordered by participant number."""
    files = [p for p in data_dir.iterdir() if PARTICIPANT_FILE.search(p.name)]
    return sorted(files, key=lambda p: int(PARTICIPANT_FILE.search(p.name).group(1)))


def load_all(data_dir: Path = Path("data/raw")) -> dict[str, UserLog]:
    """Load every participant in ``data_dir``, keyed by participant id (e.g. ``p001``)."""
    logs = (load_user(p) for p in participant_files(data_dir))
    return {log.user_id: log for log in logs}
