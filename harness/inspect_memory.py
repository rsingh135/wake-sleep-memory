"""Replay one user's first days through a memory condition and print what it remembers.

No decisions are made: events are observed and sleep runs exactly as in the runner, and the
store is printed after each sleep and at the end, with LLM calls and estimated cost by tag.
Use it to hand-check a condition's memories and its cost per sleep before a full run.

The output contains dataset text: read it locally, never paste it into commits or issues.

Usage:
    uv run python -m harness.inspect_memory --condition selfedit --user p001 --days 3
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from harness.llm import LLM, Completion, default_llm
from harness.runner import RunConfig, _sleeps_before
from memory.base import DecisionContext, MemoryModule
from memory.registry import CONDITIONS
from pab.loader import Event, UserLog, load_all

_EVERYTHING = 10**9


class CountingLLM:
    """Wraps an LLM and totals calls and estimated cost (billed calls only) per tag."""

    def __init__(self, inner: LLM) -> None:
        self._inner = inner
        self.calls: Counter[str] = Counter()
        self.usd: defaultdict[str, float] = defaultdict(float)

    def complete(self, **kwargs: Any) -> Completion:
        out = self._inner.complete(**kwargs)
        tag = kwargs.get("tag", "")
        self.calls[tag] += 1
        if not out.from_cache:
            self.usd[tag] += out.usage.cost_usd(out.model)
        return out


def _dump(log: UserLog, memory: MemoryModule, after: Event) -> str:
    ctx = DecisionContext(log.user_id, after.end + timedelta(seconds=1), [])
    return memory.recall(ctx, _EVERYTHING)


def snapshots(
    log: UserLog, memory: MemoryModule, *, days: int, sleep_gap: timedelta, budget: int
) -> list[tuple[str, str]]:
    """``(label, memory text)`` after each sleep within the first ``days`` days, and at the end."""
    keep = set(log.days[:days])
    events = [e for e in log.events if e.day in keep]
    shots: list[tuple[str, str]] = []
    prev: Event | None = None
    for e in events:
        if prev is not None and _sleeps_before(prev, e, sleep_gap):
            memory.consolidate(e.start, budget)
            shots.append((f"sleep before {e.start:%Y-%m-%d %H:%M}", _dump(log, memory, prev)))
        memory.observe(e)
        prev = e
    if prev is not None:
        shots.append((f"end of {prev.day}", _dump(log, memory, prev)))
    return shots


def main(
    condition: Annotated[str, typer.Option(help=f"One of: {', '.join(CONDITIONS)}")] = "selfedit",
    user: Annotated[str | None, typer.Option(help="Participant id (default: first).")] = None,
    days: Annotated[int, typer.Option(help="How many of the user's days to replay.")] = 3,
    data_dir: Annotated[Path, typer.Option()] = Path("data/raw"),
    store_budget: Annotated[int, typer.Option(help="Memory store tokens after sleep.")] = 8000,
) -> None:
    if condition not in CONDITIONS:
        raise typer.BadParameter(f"unknown condition {condition!r}")
    logs = load_all(data_dir)
    log = logs[user or sorted(logs)[0]]
    llm = CountingLLM(default_llm())
    memory = CONDITIONS[condition](log.user_id, llm)
    gap = RunConfig().sleep_gap
    for label, text in snapshots(log, memory, days=days, sleep_gap=gap, budget=store_budget):
        typer.echo(f"\n=== {log.user_id} {condition}: {label}\n{text or '(empty)'}")
    typer.echo(f"\nLLM calls ({log.user_id}, first {days} days):")
    for tag, n in sorted(llm.calls.items()):
        typer.echo(f"  {tag or '(untagged)'}: {n} calls, ${llm.usd[tag]:.4f} billed")
    if failures := getattr(memory, "failures", None):
        typer.echo(f"unusable or cut-off replies: {dict(failures)}")


if __name__ == "__main__":
    typer.run(main)
