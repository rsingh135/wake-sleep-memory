"""The cache store: same wake for every policy, eviction policy the only thing that forgets."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from memory.cache import KEYS, POLICIES, CacheMemory, evict
from memory.items import MemoryItem, store_tokens
from memory.registry import CONDITIONS
from tests.test_ranked import ImportanceLLM
from tests.test_selfedit import T0, ctx_for, ev, ops

# Four notes of equal length, so a budget of three always evicts exactly one.
OLD, USED, FRESH, NOISE = "habit aaaa", "habit bbbb", "habit cccc", "habit dddd"
THREE = 3 * MemoryItem(id="x", text=OLD, created=T0, last_supported=T0).tokens


def _day(policy: str, scores: dict[str, int] | None = None, **kw: Any) -> CacheMemory:
    """One day that leaves a different victim for each policy.

    OLD was written first but recalled twice late in the day. USED was written second and
    reinforced once. FRESH and NOISE were written last; FRESH was recalled once, early.
    Oldest evicts OLD; least recently used evicts USED; least frequently used evicts NOISE.
    """
    llm = ImportanceLLM(
        scores or {},
        extract=[
            ops(("ADD", "", OLD)),
            ops(("ADD", "", USED)),
            ops(("UPDATE", "m2", USED)),
            ops(("ADD", "", FRESH), ("ADD", "", NOISE)),
        ],
    )
    memory = CacheMemory(llm, policy=policy, batch_size=1, **kw)
    for i in range(1, 5):
        memory.observe(ev(i))
    by_text = {item.text: item for item in memory.items}
    by_text[FRESH].recalled(T0 + timedelta(minutes=10))
    by_text[OLD].recalled(T0 + timedelta(minutes=20))
    by_text[OLD].recalled(T0 + timedelta(minutes=30))
    return memory


def _texts(memory: CacheMemory) -> list[str]:
    return [item.text for item in memory.items]


@pytest.mark.parametrize(
    ("policy", "victim"), [("oldest", OLD), ("lru", USED), ("lfu", NOISE), ("scored", NOISE)]
)
def test_each_policy_evicts_its_own_victim(policy: str, victim: str) -> None:
    # The rubric rates every note the same, so the scored policy is decided by recall alone.
    memory = _day(policy, {OLD: 5, USED: 5, FRESH: 5, NOISE: 5})
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
    assert set(_texts(memory)) == {OLD, USED, FRESH, NOISE} - {victim}
    assert memory.store_tokens <= THREE
    assert (memory.stats["sleeps_over_budget"], memory.stats["items_cut"]) == (1, 1)


def test_scored_policy_keeps_an_important_note_that_was_never_recalled() -> None:
    memory = _day("scored", {OLD: 2, USED: 2, FRESH: 2, NOISE: 10})
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
    assert NOISE in _texts(memory) and len(memory.items) == 3


def test_sleep_makes_no_rewrite_call_and_only_the_scored_policy_scores() -> None:
    for policy in POLICIES:
        memory = _day(policy)
        memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
        tags = memory._llm.tags()
        assert "selfedit_sleep" not in tags
        assert ("importance" in tags) == (policy == "scored")


def test_nothing_is_evicted_while_the_store_fits() -> None:
    memory = _day("lru")
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=8000)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE]
    assert (memory.stats["sleeps_over_budget"], memory.stats["items_cut"]) == (0, 0)


def test_recall_is_relevance_only_and_feeds_the_next_eviction() -> None:
    # Same recalls under every policy; under LRU the recalled note outlives the others.
    memory = _day("lru")
    noise = next(i for i in memory.items if i.text == NOISE)
    ctx = ctx_for(ev(600, summary=NOISE))
    assert memory.recall(ctx, budget_tokens=noise.tokens) == noise.line
    assert (noise.recalls, noise.last_recalled) == (1, ctx.time)
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=noise.tokens)
    assert _texts(memory) == [NOISE]


def test_evict_stops_as_soon_as_the_store_fits_and_keeps_order() -> None:
    items = [
        MemoryItem(id=f"m{n}", text=text, created=T0 + timedelta(minutes=n), last_supported=T0)
        for n, text in enumerate([OLD, USED, FRESH, NOISE])
    ]
    kept, evicted = evict(items, THREE, KEYS["oldest"])
    assert [i.id for i in kept] == ["m1", "m2", "m3"] and [i.id for i in evicted] == ["m0"]
    kept, evicted = evict(items, 0, KEYS["oldest"])
    assert kept == [] and store_tokens(evicted) == store_tokens(items)


def test_registry_and_unknown_policy() -> None:
    llm = ImportanceLLM({})
    for name, factory in CONDITIONS.items():
        if name.startswith("evict-"):
            assert factory("u", llm).name == name
    assert CONDITIONS["evict-scored"]("u", llm).config.w_recall == 1.0
    assert CONDITIONS["evict-scored-no-recall"]("u", llm).config.w_recall == 0.0
    with pytest.raises(ValueError, match="unknown eviction policy"):
        CacheMemory(llm, policy="random")


# --- concurrent sleep: wake and a background sleep share the store ---------------------------

SLEEP_AT = T0 + timedelta(hours=1)
HALF_HOUR = timedelta(minutes=30)
LATE = "habit eeee"


def _sleeping(commit: str) -> CacheMemory:
    """LRU store whose sleep started at SLEEP_AT, chose to evict USED, and lands 30 min on."""
    memory = _day("lru", sleep_duration=HALF_HOUR, commit=commit)
    memory.consolidate(SLEEP_AT, budget_tokens=THREE)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE]  # nothing has landed yet
    return memory


def _minutes_after_sleep(memory: CacheMemory, minutes: int, summary: str = "") -> None:
    memory.observe(ev(60 + minutes, summary=summary))


@pytest.mark.parametrize("commit", ["overwrite", "validate", "invalidate"])
def test_an_undisturbed_sleep_lands_when_its_duration_has_passed(commit: str) -> None:
    memory = _sleeping(commit)
    _minutes_after_sleep(memory, 29)
    assert USED in _texts(memory)
    _minutes_after_sleep(memory, 30)
    assert _texts(memory) == [OLD, FRESH, NOISE]
    assert (memory.stats["items_cut"], memory.stats["lost_writes"]) == (1, 0)
    assert memory.stats["aborted_evictions"] == memory.stats["commits_over_budget"] == 0
    assert memory.stats["replans"] == 0


def _disturb(memory: CacheMemory) -> None:
    """During the sleep, wake recalls the note being evicted and writes a new one."""
    used = next(i for i in memory.items if i.text == USED)
    shown = memory.recall(ctx_for(ev(70, summary=USED)), budget_tokens=used.tokens)
    assert shown == used.line
    assert (memory.stats["reads_during_sleep"], memory.stats["stale_reads"]) == (1, 1)
    memory._llm.queues["selfedit_extract"].append(ops(("ADD", "", LATE), ("UPDATE", "m1", OLD)))
    _minutes_after_sleep(memory, 15)
    assert LATE in _texts(memory)


def test_overwrite_loses_what_wake_did_during_the_sleep() -> None:
    memory = _sleeping("overwrite")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    assert _texts(memory) == [OLD, FRESH, NOISE]  # the new note is gone, USED evicted anyway
    old = next(i for i in memory.items if i.text == OLD)
    assert old.version == 1  # wake's write to it was rolled back
    stats = memory.stats
    assert (stats["lost_writes"], stats["lost_recalls"], stats["evicted_in_use"]) == (2, 1, 1)
    assert stats["aborted_evictions"] == 0


def test_validate_keeps_wakes_writes_and_drops_the_stale_eviction() -> None:
    memory = _sleeping("validate")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE, LATE]
    used = next(i for i in memory.items if i.text == USED)
    old = next(i for i in memory.items if i.text == OLD)
    assert (used.recalls, old.version) == (1, 2)
    stats = memory.stats
    assert (stats["aborted_evictions"], stats["items_cut"], stats["commits_over_budget"]) == (
        1,
        0,
        1,
    )
    assert stats["lost_writes"] == stats["lost_recalls"] == stats["evicted_in_use"] == 0
    # The next sleep sees the recall and the new note, and brings the store back under budget.
    memory.consolidate(SLEEP_AT + timedelta(hours=2), budget_tokens=THREE)
    _minutes_after_sleep(memory, 151)
    assert memory.store_tokens <= THREE and USED in _texts(memory)


def test_invalidate_plans_again_and_lands_within_budget_with_nothing_lost() -> None:
    memory = _sleeping("invalidate")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    # Planned again on the live store: the recalled note and the new one stay, and the two
    # least recently used go instead.
    assert _texts(memory) == [OLD, USED, LATE]
    assert memory.store_tokens <= THREE
    stats = memory.stats
    assert (stats["replans"], stats["items_cut"], stats["commits_over_budget"]) == (1, 2, 0)
    assert stats["lost_writes"] == stats["lost_recalls"] == stats["evicted_in_use"] == 0
    assert stats["aborted_evictions"] == 0


def test_invalidate_replans_before_wakes_next_read() -> None:
    memory = _sleeping("invalidate")
    used = next(i for i in memory.items if i.text == USED)
    ctx = ctx_for(ev(70, summary=USED))
    memory.recall(ctx, budget_tokens=used.tokens)  # reads a note the plan evicts
    memory.recall(ctx, budget_tokens=used.tokens)  # the plan has caught up: no longer stale
    assert (memory.stats["stale_reads"], memory.stats["replans"]) == (1, 1)


def test_overwrite_brings_back_a_note_wake_deleted() -> None:
    memory = _sleeping("overwrite")
    memory._llm.queues["selfedit_extract"].append(ops(("DELETE", "m3", "")))
    _minutes_after_sleep(memory, 15)
    assert FRESH not in _texts(memory)
    _minutes_after_sleep(memory, 31)
    assert FRESH in _texts(memory) and memory.stats["lost_writes"] == 1


def test_a_new_sleep_first_lands_the_one_still_running() -> None:
    memory = _sleeping("validate")
    memory.consolidate(SLEEP_AT + timedelta(minutes=10), budget_tokens=THREE)
    assert USED not in _texts(memory) and memory.stats["sleeps"] == 2


def test_scored_sleep_scores_the_snapshot_and_validate_carries_the_scores_over() -> None:
    memory = _day("scored", {OLD: 9, USED: 9, FRESH: 9, NOISE: 9}, sleep_duration=HALF_HOUR)
    memory.consolidate(SLEEP_AT, budget_tokens=8000)
    assert all(item.importance is None for item in memory.items)  # not landed yet
    _minutes_after_sleep(memory, 31)
    assert [round(item.importance, 3) for item in memory.items] == [round(8 / 9, 3)] * 4


def test_concurrent_conditions_are_registered() -> None:
    llm = ImportanceLLM({})
    names = [n for n in CONDITIONS if "-concurrent-" in n]
    assert len(names) == 6
    for name in names:
        memory = CONDITIONS[name]("u", llm)
        assert memory.name == name and memory._sleep_duration == HALF_HOUR
    with pytest.raises(ValueError, match="unknown commit protocol"):
        CacheMemory(llm, policy="lru", commit="hope")


def test_trigger_conditions_use_the_trigger_purpose() -> None:
    from memory.registry import CONDITIONS
    from memory.selfedit import PURPOSES

    for name in ("selfedit-trigger", "evict-oldest-trigger", "evict-scored-trigger"):
        memory = CONDITIONS[name]("u", None)
        assert memory.name == name
        assert memory._purpose == PURPOSES["trigger"]
    assert CONDITIONS["selfedit"]("u", None)._purpose == PURPOSES["habit"]
