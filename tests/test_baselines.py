from datetime import timedelta
from pathlib import Path

from memory.base import DecisionContext, approx_tokens
from memory.baselines.recency import RecencyMemory
from pab.loader import load_user
from pab.samples import visible_history


def _fed(two_day_user: Path, memory: RecencyMemory, upto: int):
    log = load_user(two_day_user)
    for e in log.events[:upto]:
        memory.observe(e)
    t = log.events[upto].start
    ctx = DecisionContext("p900", t, visible_history(log.events, t, timedelta(minutes=5)))
    return log, ctx


def test_recency_excludes_window_and_respects_budget(two_day_user: Path) -> None:
    memory = RecencyMemory()
    log, ctx = _fed(two_day_user, memory, upto=15)
    text = memory.recall(ctx, budget_tokens=10_000)
    assert text
    for e in ctx.recent:
        assert e.render() not in text
    small = memory.recall(ctx, budget_tokens=30)
    assert approx_tokens(small) <= 30
    # newest lines win under a tight budget
    assert small.splitlines()[-1] == text.splitlines()[-1]


def test_recency_sleep_forgets_oldest(two_day_user: Path) -> None:
    memory = RecencyMemory()
    log, ctx = _fed(two_day_user, memory, upto=15)
    memory.consolidate(ctx.time, budget_tokens=100)
    assert memory.store_tokens <= 100
    assert log.events[0].render() not in memory.recall(ctx, 10_000)


def test_full_never_forgets(two_day_user: Path) -> None:
    memory = RecencyMemory("full", fixed_recall_budget=10_000)
    log, ctx = _fed(two_day_user, memory, upto=15)
    memory.consolidate(ctx.time, budget_tokens=10)
    assert log.events[0].render() in memory.recall(ctx, budget_tokens=10)
