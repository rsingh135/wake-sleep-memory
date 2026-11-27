"""Replay one user's first days through a memory condition and print what it remembers.

No decisions are made: events are observed and sleep runs exactly as in the runner, and the
store is printed after each sleep and at the end, with LLM calls and estimated cost by tag.
Use it to hand-check a condition's memories and its cost per sleep before a full run.

With ``--recall-budget`` it also prints what the condition would recall at the start of each
chatbot session (the moments a decision should say yes), from the agent's window before it.

``--log`` replays an exported event log instead of a ProAgentBench participant, e.g. your own
screen from ``screenpipe.load``.

The output contains dataset or screen text: read it locally, never paste it into commits or
issues.

Usage:
    uv run python -m harness.inspect_memory --condition selfedit --user p001 --days 3
    uv run python -m harness.inspect_memory --condition importance \\
        --log data/screenpipe/me.json --days 5 --store-budget 400 --recall-budget 150
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import typer

from harness.llm import LLM, Completion, default_llm
from harness.runner import RunConfig, _sleeps_before, finished_history
from memory.base import DecisionContext, MemoryModule
from memory.registry import CONDITIONS
from pab.loader import Event, UserLog, load_all
from screenpipe.loader import read_log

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
    log: UserLog,
    memory: MemoryModule,
    *,
    days: int,
    sleep_gap: timedelta,
    budget: int,
    recall_budget: int | None = None,
    window: timedelta = timedelta(minutes=5),
) -> list[tuple[str, str]]:
    """``(label, memory text)`` after each sleep within the first ``days`` days, and at the end.

    With ``recall_budget``, also what is recalled when a chatbot session starts: the memory text
    a decision at that moment would get, given the events that ended in the window before it.
    """
    keep = set(log.days[:days])
    events = [e for e in log.events if e.day in keep]
    shots: list[tuple[str, str]] = []
    prev: Event | None = None
    for i, e in enumerate(events):
        if prev is not None and _sleeps_before(prev, e, sleep_gap):
            memory.consolidate(e.start, budget)
            shots.append((f"sleep before {e.start:%Y-%m-%d %H:%M}", _dump(log, memory, prev)))
        if recall_budget is not None and e.is_llm and not (prev and prev.is_llm):
            recent = finished_history(events[:i], e.start, window)
            ctx = DecisionContext(log.user_id, e.start, recent)
            label = f"recall at {e.llm_platform or 'chatbot'} session {e.start:%Y-%m-%d %H:%M}"
            shots.append((label, memory.recall(ctx, recall_budget)))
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
    log_file: Annotated[
        Path | None,
        typer.Option("--log", help="Replay this exported log (screenpipe.load) instead."),
    ] = None,
    store_budget: Annotated[int, typer.Option(help="Memory store tokens after sleep.")] = 8000,
    recall_budget: Annotated[
        int | None,
        typer.Option(
            help="Also print what is recalled, in this many tokens, at each chatbot session."
        ),
    ] = None,
) -> None:
    if condition not in CONDITIONS:
        raise typer.BadParameter(f"unknown condition {condition!r}")
    if log_file is not None:
        log = read_log(log_file)
    else:
        logs = load_all(data_dir)
        log = logs[user or sorted(logs)[0]]
    llm = CountingLLM(default_llm())
    memory = CONDITIONS[condition](log.user_id, llm)
    cfg = RunConfig()
    shots = snapshots(
        log,
        memory,
        days=days,
        sleep_gap=cfg.sleep_gap,
        budget=store_budget,
        recall_budget=recall_budget,
        window=cfg.window,
    )
    for label, text in shots:
        typer.echo(f"\n=== {log.user_id} {condition}: {label}\n{text or '(empty)'}")
    typer.echo(f"\nLLM calls ({log.user_id}, first {days} days):")
    for tag, n in sorted(llm.calls.items()):
        typer.echo(f"  {tag or '(untagged)'}: {n} calls, ${llm.usd[tag]:.4f} billed")
    if failures := getattr(memory, "failures", None):
        typer.echo(f"unusable or cut-off replies: {dict(failures)}")


if __name__ == "__main__":
    typer.run(main)
