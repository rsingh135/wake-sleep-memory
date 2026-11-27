"""Read screenpipe's SQLite database and segment its frames into :class:`pab.loader.Event`.

screenpipe (``~/.screenpipe/db.sqlite``) stores one ``frames`` row per capture: a UTC
timestamp, the app, the window title, the browser URL when there is one, and the text on
screen. A ProAgentBench event is one stretch of activity in one window, so consecutive frames
of the same app and window become one event:

* The event ends where the next one starts, since capture is triggered by app and window
  switches. After a gap longer than ``max_gap`` (the machine was idle or recording was off) it
  ends at its own last frame instead.
* An event is a chatbot session when its URL, app or (in a browser with no URL) window title
  names a known assistant. screenpipe does not keep typed text by default, so ``queries`` is
  always empty: this data can show *when* help was sought, not what was asked.
* ``summary`` is left empty here; :mod:`screenpipe.summarize` fills it from the screen text.

The database is opened read-only. Everything read from it is personal data: write outputs
under ``data/`` (gitignored) and never commit them.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from urllib.parse import urlsplit

from pab.loader import Event, Screen, UserLog

DEFAULT_DB = Path.home() / ".screenpipe" / "db.sqlite"
MAX_GAP = timedelta(minutes=5)
# Screen text kept per event for the summarizer: enough to tell what the work is.
TEXT_CHARS = 2000

# Platform -> (URL host suffixes, native app names, browser window-title markers).
CHATBOTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "ChatGPT": (("chatgpt.com", "chat.openai.com"), ("ChatGPT",), ("ChatGPT",)),
    "Claude": (("claude.ai",), ("Claude",), ("Claude",)),
    "Gemini": (("gemini.google.com", "aistudio.google.com"), ("Gemini",), ("Gemini",)),
    "Perplexity": (("perplexity.ai",), ("Perplexity",), ("Perplexity",)),
    "Copilot": (("copilot.microsoft.com",), ("Copilot",), ("Microsoft Copilot",)),
    "DeepSeek": (("chat.deepseek.com",), ("DeepSeek",), ("DeepSeek",)),
    "Grok": (("grok.com",), ("Grok",), ("Grok",)),
}
BROWSERS = frozenset(
    {"Arc", "Brave Browser", "Dia", "Firefox", "Google Chrome", "Microsoft Edge", "Safari", "Zen"}
)


@dataclass(frozen=True)
class Frame:
    """One screenpipe capture, with its timestamp already in local wall-clock time."""

    id: int
    time: datetime
    app: str
    window: str
    url: str = ""
    text: str = ""


@dataclass
class Capture:
    """An event plus the screen text it was built from (never shown to agents as is)."""

    event: Event
    text: str = ""


def detect_chatbot(app: str, window: str, url: str) -> str | None:
    """The assistant this window belongs to, or None.

    The URL decides when there is one. A window title only counts inside a browser that
    reported no URL, and must end with the assistant's name (as tab titles do), so a document
    that merely mentions an assistant is not a session.
    """
    host = _host(url)
    for platform, (hosts, apps, titles) in CHATBOTS.items():
        if host:
            if any(host == h or host.endswith("." + h) for h in hosts):
                return platform
        elif app in apps or (app in BROWSERS and any(window.rstrip().endswith(t) for t in titles)):
            return platform
    return None


def _host(url: str) -> str:
    if not url:
        return ""
    return (urlsplit(url if "//" in url else "//" + url).hostname or "").lower()


def parse_timestamp(value: str, tz: tzinfo | None = None) -> datetime:
    """A screenpipe timestamp (UTC, several text forms) as naive local wall-clock time.

    Local time, because sleeps and days in the harness follow the person's day. ``tz`` defaults
    to the system timezone.
    """
    text = value.strip().removesuffix(" UTC").replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(tz).replace(tzinfo=None)


def read_frames(
    db: Path = DEFAULT_DB,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    tz: tzinfo | None = None,
) -> Iterator[Frame]:
    """Focused frames with an app name, oldest first; ``start``/``end`` are local times."""
    if not db.exists():
        raise FileNotFoundError(f"No screenpipe database at {db}")
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id, timestamp, app_name, window_name, browser_url, full_text FROM frames "
            "WHERE app_name IS NOT NULL AND app_name != '' "
            "AND (focused IS NULL OR focused = 1) ORDER BY timestamp, id"
        )
        for frame_id, timestamp, app, window, url, text in rows:
            time = parse_timestamp(timestamp, tz)
            if (start and time < start) or (end and time >= end):
                continue
            yield Frame(frame_id, time, app, window or "", url or "", text or "")
    finally:
        con.close()


def segment(
    frames: Iterable[Frame], user_id: str = "me", *, max_gap: timedelta = MAX_GAP
) -> list[Capture]:
    """Group consecutive frames of one app and window into events (see the module docstring)."""
    captures: list[Capture] = []
    group: list[Frame] = []

    def close(next_start: datetime | None) -> None:
        first, last = group[0], group[-1]
        contiguous = next_start is not None and next_start - last.time <= max_gap
        url = next((f.url for f in group if f.url), "")
        platform = detect_chatbot(first.app, first.window, url)
        event = Event(
            event_id=f"{user_id}_sp_{first.id}",
            user_id=user_id,
            index=len(captures),
            start=first.time,
            end=next_start if contiguous else last.time,
            is_llm=platform is not None,
            llm_platform=platform,
            screens=[Screen(application=first.app, window=first.window, timestamp=first.time)],
        )
        captures.append(Capture(event, max((f.text for f in group), key=len)[:TEXT_CHARS]))

    for frame in frames:
        if group:
            last = group[-1]
            same = (frame.app, frame.window) == (last.app, last.window)
            if not same or frame.time - last.time > max_gap:
                close(frame.time)
                group = []
        group.append(frame)
    if group:
        close(None)
    return captures


def to_log(captures: Iterable[Capture], user_id: str = "me") -> UserLog:
    return UserLog(user_id=user_id, events=[c.event for c in captures])


def write_log(log: UserLog, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(log.model_dump_json(indent=1), encoding="utf-8")


def read_log(path: Path) -> UserLog:
    return UserLog.model_validate_json(path.read_text(encoding="utf-8"))
