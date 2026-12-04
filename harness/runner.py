"""Wake/sleep replay: drive one memory module through a user's events and score decisions.

For each user, events are fed to ``memory.observe`` in time order. Before a decision at time
``t``, every event that started before ``t`` has been observed and nothing else. Sleep
(``memory.consolidate``) runs when the calendar day changes or after a long idle gap, before
the first event of the new period is observed. With ``sleep_interval`` set it also runs every
that often while the person is active, as an always-on agent's background sleep would.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel

from harness.agent import Decision, DecisionResult, decide
from harness.llm import DECISION_MODEL, LLM, Usage
from memory.base import DecisionContext, MemoryModule
from pab.loader import Event, UserLog
from pab.samples import DecisionSample, visible_history


def finished_history(events: list[Event], t: datetime, window: timedelta) -> list[Event]:
    """The agent's window: events in ``[t - window, t)`` that have also ended by ``t``."""
    return [e for e in visible_history(events, t, window) if e.end <= t]


# The decision's reasoning effort when a run does not set one (every `harness.run` result
# before #61).
DECISION_EFFORT = "low"


class RunConfig(BaseModel):
    window: timedelta = timedelta(minutes=5)
    sleep_gap: timedelta = timedelta(hours=4)
    sleep_interval: timedelta | None = None  # also sleep this often during activity
    recall_budget: int = 2000
    store_budget: int = 8000
    decision_model: str = DECISION_MODEL
    decision_effort: str = DECISION_EFFORT
    prompt_variant: str = "evidence"
    # Decisions in flight per user. A decision never feeds back into the memory, so more than
    # one only shortens the wall clock (on a polled tier every call waits for its poll).
    decision_workers: int = 1


class DecisionRecord(BaseModel):
    sample_id: str
    user_id: str
    condition: str
    need_help_true: bool
    query_true: str | None
    decision: Decision
    memory_tokens: int
    usage: Usage
    from_cache: bool
    model: str = DECISION_MODEL


def _sleeps_before(prev: Event | None, nxt: Event, gap: timedelta) -> bool:
    if prev is None:
        return False
    return nxt.day != prev.day or nxt.start - prev.end > gap


def sleep_times(log: UserLog, gap: timedelta) -> list[datetime]:
    """Start times of the events that :func:`replay_user` consolidates before observing.

    Interval sleeps (``RunConfig.sleep_interval``) are not included: this counts the day and
    idle-gap sleeps that the history strata are defined on.

    A decision at ``t`` has slept ``bisect_left(sleep_times(...), t)`` times, except in the rare
    case where an event still running at ``t`` holds back the events after it (and their
    sleeps) until it ends.
    """
    ev = log.events
    return [ev[i].start for i in range(1, len(ev)) if _sleeps_before(ev[i - 1], ev[i], gap)]


def replay_user(
    log: UserLog,
    samples: Iterable[DecisionSample],
    memory: MemoryModule,
    llm: LLM,
    cfg: RunConfig,
) -> list[DecisionRecord]:
    events = log.events
    decided: list[tuple[DecisionSample, Future[DecisionResult]]] = []
    i = 0  # next event to observe
    slept = events[0].start if events else None  # last sleep, or the start of the log
    pool = ThreadPoolExecutor(cfg.decision_workers) if cfg.decision_workers > 1 else None
    with pool or nullcontext():
        for s in sorted(samples, key=lambda s: s.time):
            # An event is known once it has ended: one still running at the decision time would
            # show its end time and a summary of what happens after it.
            while i < len(events) and events[i].start < s.time and events[i].end <= s.time:
                prev = events[i - 1] if i else None
                due = cfg.sleep_interval and events[i].start - slept >= cfg.sleep_interval
                if _sleeps_before(prev, events[i], cfg.sleep_gap) or due:
                    memory.consolidate(events[i].start, cfg.store_budget)
                    slept = events[i].start
                memory.observe(events[i])
                i += 1
            assert all(e.end <= s.time for e in events[:i])

            ctx = DecisionContext(
                user_id=log.user_id,
                time=s.time,
                recent=finished_history(events, s.time, cfg.window),
            )
            # Recall happens here, in time order; only the decision call may run alongside.
            memory_text = memory.recall(ctx, cfg.recall_budget)
            decided.append((s, _send(pool, llm, ctx, memory_text, cfg)))
    return [
        DecisionRecord(
            sample_id=s.sample_id,
            user_id=log.user_id,
            condition=memory.name,
            need_help_true=s.need_help,
            query_true=s.query,
            decision=result.decision,
            memory_tokens=result.prompt_tokens_memory,
            usage=result.usage,
            from_cache=result.from_cache,
            model=cfg.decision_model,
        )
        for s, pending in decided
        for result in [pending.result()]
    ]


def _send(
    pool: ThreadPoolExecutor | None,
    llm: LLM,
    ctx: DecisionContext,
    memory_text: str,
    cfg: RunConfig,
) -> Future[DecisionResult]:
    """The decision call, sent to ``pool`` or, without one, made here and now."""
    call = {
        "model": cfg.decision_model,
        "effort": cfg.decision_effort,
        "variant": cfg.prompt_variant,
    }
    if pool is not None:
        return pool.submit(decide, llm, ctx, memory_text, **call)
    done: Future[DecisionResult] = Future()
    done.set_result(decide(llm, ctx, memory_text, **call))
    return done


def run_condition(
    logs: dict[str, UserLog],
    samples: list[DecisionSample],
    make_memory: Callable[[str], MemoryModule],
    llm: LLM,
    cfg: RunConfig,
    max_workers: int = 8,
) -> list[DecisionRecord]:
    """Replay every user that has samples, users in parallel, each with a fresh memory."""
    by_user: dict[str, list[DecisionSample]] = defaultdict(list)
    for s in samples:
        by_user[s.user_id].append(s)

    def one(user: str) -> list[DecisionRecord]:
        return replay_user(logs[user], by_user[user], make_memory(user), llm, cfg)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(one, sorted(by_user)))
    return [r for user_records in results for r in user_records]


def write_records(records: list[DecisionRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def read_records(path: Path) -> list[DecisionRecord]:
    with path.open(encoding="utf-8") as f:
        return [DecisionRecord.model_validate_json(line) for line in f if line.strip()]
