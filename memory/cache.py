"""The memory store as a fixed-capacity cache: one store, one swappable eviction policy.

Wake is B's (:class:`memory.selfedit.SelfEditMemory`): the same batched extraction writes the
same notes for every policy. What differs from B is sleep. There is no LLM rewrite: when the
store is over its token capacity, the eviction policy alone decides what is forgotten, so two
policies given the same day differ only in which notes they drop. (B's rewrite is told the
budget and compresses to it, which made the LLM do most of the forgetting in B and C alike;
``selfedit`` stays as that "summarise to fit" baseline.)

A recall into a decision is a cache hit: it bumps the note's ``recalls`` and ``last_recalled``.
A write (the note is added, or gains evidence) also counts as an access, otherwise a new note
would be the first one evicted. Recall order is relevance only, the same for every policy, so
the counts a policy reads are not shaped by that policy's own ranking.

Policies, each evicting until the store fits:

* ``oldest``: first in, first out, by creation time.
* ``lru``: least recently accessed (written or recalled).
* ``lfu``: fewest accesses (writes plus recalls); ties go to the least recent.
* ``scored``: lowest ``importance x recency`` per token (:func:`memory.importance.forget`),
  where importance mixes the LLM rubric score, observed evidence and recall frequency, and a
  recall refreshes recency.

Capacity is enforced at sleep, where the runner supplies the budget; during the day the store
can run over by what that day's activity wrote.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from harness.llm import LLM
from memory.importance import ImportanceConfig, forget, score_importance
from memory.items import MemoryItem, store_tokens
from memory.selfedit import SelfEditMemory

# Sort keys: the item with the smallest key is evicted first.
EvictionKey = Callable[[MemoryItem], Any]

KEYS: dict[str, EvictionKey] = {
    "oldest": lambda i: (i.created, i.id),
    "lru": lambda i: (i.last_access, i.id),
    "lfu": lambda i: (i.support + i.recalls, i.last_access, i.id),
}
POLICIES = (*KEYS, "scored")

# The scored policy's default: recall frequency weighs as much as the rubric score and the
# observed evidence together. Fixed before any run; not tuned on data.
SCORED = ImportanceConfig(w_recall=1.0)


def evict(
    items: Sequence[MemoryItem], budget_tokens: int, key: EvictionKey
) -> tuple[list[MemoryItem], list[MemoryItem]]:
    """Evict in ``key`` order until the rest fit. Returns ``(kept, evicted)``, kept in order."""
    used = store_tokens(list(items))
    gone: set[str] = set()
    for item in sorted(items, key=key):
        if used <= budget_tokens:
            break
        gone.add(item.id)
        used -= item.tokens
    return [i for i in items if i.id not in gone], [i for i in items if i.id in gone]


class CacheMemory(SelfEditMemory):
    def __init__(
        self,
        llm: LLM,
        *,
        policy: str,
        name: str | None = None,
        config: ImportanceConfig | None = None,
        **selfedit_kwargs: Any,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown eviction policy {policy!r}; one of {', '.join(POLICIES)}")
        super().__init__(llm, **selfedit_kwargs)
        self.policy = policy
        self.name = name or f"evict-{policy}"
        self.config = config or SCORED

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._extract()
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], self.store_tokens)
        if self.policy == "scored" and self.config.w_llm > 0 and self.items:
            score_importance(self._llm, self.items)
            if any(item.importance is None for item in self.items):
                self.failures["importance"] += 1  # retried at the next sleep
        self.stats["sleeps_over_budget"] += self.store_tokens > budget_tokens
        if self.policy == "scored":
            self.items, evicted = forget(self.items, budget_tokens, now, self.config)
        else:
            self.items, evicted = evict(self.items, budget_tokens, KEYS[self.policy])
        self.stats["items_cut"] += len(evicted)
        self._changed = False
        self._edited.clear()
