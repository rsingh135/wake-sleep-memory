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
