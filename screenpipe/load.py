"""Export a screenpipe recording as an event log the harness can replay.

Usage:
    uv run python -m screenpipe.load --start 2026-11-28 --end 2026-12-03 --summarize

Reads ``~/.screenpipe/db.sqlite`` read-only and writes ``data/screenpipe/<user>.json``
(gitignored). The output holds window titles and summaries of your own screen: keep it local.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from harness.llm import default_llm
from screenpipe.loader import DEFAULT_DB, read_frames, segment, to_log, write_log
from screenpipe.summarize import summarize


def main(
    db: Annotated[Path, typer.Option(help="screenpipe SQLite database.")] = DEFAULT_DB,
    start: Annotated[datetime | None, typer.Option(help="First local time to include.")] = None,
    end: Annotated[datetime | None, typer.Option(help="Local time to stop before.")] = None,
    user: Annotated[str, typer.Option(help="User id for the log.")] = "me",
    out: Annotated[Path | None, typer.Option(help="Default: data/screenpipe/<user>.json")] = None,
    with_summaries: Annotated[
        bool,
        typer.Option(
            "--summarize",
            help="Summarize each event with one LLM call. Sends up to 2,000 characters of "
            "on-screen text per event to the Anthropic API.",
        ),
    ] = False,
) -> None:
    if not db.exists():
        raise typer.BadParameter(f"no screenpipe database at {db}; is screenpipe recording?")
    captures = segment(read_frames(db, start=start, end=end), user)
    if not captures:
        raise typer.BadParameter(f"no frames in {db} for that time range")
    summarized = summarize(captures, default_llm()) if with_summaries else 0
    log = to_log(captures, user)
    path = out or Path("data/screenpipe") / f"{user}.json"
    write_log(log, path)

    sessions = Counter(e.llm_platform for e in log if e.is_llm)
    typer.echo(f"{len(log)} events over {len(log.days)} day(s) -> {path}")
    typer.echo(f"chatbot sessions: {sum(sessions.values())} {dict(sessions)}")
    typer.echo(f"summarized: {summarized}" if with_summaries else "summaries: none (--summarize)")


if __name__ == "__main__":
    typer.run(main)
