"""Builders for synthetic ProAgentBench-shaped events. Tests never use real participant data."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

BASE = datetime(2025, 12, 1, 9, 0, 0)


def raw_event(
    user: str,
    index: int,
    start: datetime,
    seconds: float = 60,
    *,
    app: str = "editor.exe",
    window: str = "notes.txt",
    llm: bool = False,
    queries: list[str] | None = None,
    summary: str = "",
) -> dict:
    """Build one event dict in the ProAgentBench JSON shape."""
    end = start + timedelta(seconds=seconds)
    fmt = "%Y-%m-%d %H:%M:%S.%f"
    event = {
        "front_event_id": None,
        "back_event_id": None,
        "event_id": f"{user}_1_{index}",
        "index": index,
        "start_time": start.strftime(fmt)[:-3],
        "end_time": end.strftime(fmt)[:-3],
        "is_llm_event": llm,
        "is_related_to_final_llm_event": False,
        "user_id": user,
        "event_summary": summary or f"event {index}",
        "detailed_description": "pipeline text that agents must never see",
        "content": [
            {
                "application": app,
                "window": window,
                "screenshot": f"screens/{index}.png",
                "summary": "",
                "is_sensitive": False,
                "is_llm_event": llm,
                "timestamp": start.strftime(fmt)[:-3],
            }
        ],
    }
    if llm:
        event["llm_platform"] = app
        event["conversation"] = {"user_queries": queries or [f"question {index}"]}
    return event


def write_user(path: Path, user: str, events: list[dict]) -> Path:
    payload = {
        "metadata": {"participant_id": user, "total_events": len(events)},
        "events": events,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
