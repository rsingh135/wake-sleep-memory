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

**Concurrent sleep.** With ``sleep_duration`` above zero, sleep is a background job: it plans
on a snapshot taken when it starts and its result lands ``sleep_duration`` later, while wake
keeps writing notes and recalling them. Wake and sleep are then two agents sharing one store,
and each note carries a version (bumped by every write) so a copy can be told from the live
note. How the result is committed is the coherence protocol:

* ``overwrite``: the store becomes what sleep planned, as when a consolidation job rewrites a
  memory file whole. Notes wake added or changed meanwhile are lost, and so are its recall
  counts; a note wake deleted comes back.
* ``validate``: compare-and-swap per note. An eviction is applied only if the note's stamp
  (version and recall count) is what the snapshot saw; otherwise wake's newer state wins and
  the eviction is dropped. Notes added meanwhile stay. The store can end over capacity until
  the next sleep.

* ``invalidate``: a write or recall by wake invalidates sleep's copy of that note, and sleep
  plans again on the live store before wake's next read and before it lands. Nothing is lost
  and the store lands within capacity; the price is the extra planning (``replans``), which
  for the scored policy can mean extra importance calls. The landing time is not pushed back.

``stats`` counts what went wrong or was prevented: ``stale_reads`` (wake recalled a note the
running sleep had already chosen to evict), ``evicted_in_use`` (such a note was then evicted
anyway), ``lost_writes``, ``lost_recalls``, ``aborted_evictions`` and ``commits_over_budget``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from harness.llm import LLM
from memory.base import DecisionContext
from memory.importance import ImportanceConfig, forget, score_importance
from memory.items import MemoryItem, store_tokens
from memory.selfedit import SelfEditMemory
from pab.loader import Event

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


COMMITS = ("overwrite", "validate", "invalidate")


@dataclass
class _RunningSleep:
    """A sleep that has planned on a snapshot and not yet committed."""

    commit_at: datetime
    budget: int
    seen: dict[str, tuple[int, int]]  # note id -> stamp when the snapshot was taken
    kept: list[MemoryItem]  # the planned store (copies, with any new importance scores)
    evicted: set[str]


class CacheMemory(SelfEditMemory):
    def __init__(
        self,
        llm: LLM,
        *,
        policy: str,
        name: str | None = None,
        config: ImportanceConfig | None = None,
        sleep_duration: timedelta = timedelta(0),
        commit: str = "validate",
        **selfedit_kwargs: Any,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown eviction policy {policy!r}; one of {', '.join(POLICIES)}")
        if commit not in COMMITS:
            raise ValueError(f"unknown commit protocol {commit!r}; one of {', '.join(COMMITS)}")
        super().__init__(llm, **selfedit_kwargs)
        self.policy = policy
        self.name = name or f"evict-{policy}"
        self.config = config or SCORED
        self._sleep_duration = sleep_duration
        self._commit_protocol = commit
        self._running: _RunningSleep | None = None

    # --- wake: every entry point first lands a sleep that has finished by then --------------

    def observe(self, event: Event) -> None:
        self._land(event.start)
        super().observe(event)

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        self._land(ctx.time)
        self._replan(ctx.time)
        return super().recall(ctx, budget_tokens)

    def _show(self, items: Sequence[MemoryItem], at: datetime) -> str:
        if self._running is not None:
            self.stats["reads_during_sleep"] += len(items)
            self.stats["stale_reads"] += sum(i.id in self._running.evicted for i in items)
        return super()._show(items, at)

    # --- sleep --------------------------------------------------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._land(now, force=True)  # a sleep still running finishes before the next starts
        self._extract()
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], self.store_tokens)
        self.stats["sleeps_over_budget"] += self.store_tokens > budget_tokens
        self._running = self._snapshot_plan(now, now + self._sleep_duration, budget_tokens)
        self._changed = False
        self._edited.clear()
        self._land(now)

    def _snapshot_plan(self, now: datetime, commit_at: datetime, budget: int) -> _RunningSleep:
        snapshot = [item.model_copy(deep=True) for item in self.items]
        kept, evicted = self._plan(snapshot, now, budget)
        return _RunningSleep(
            commit_at=commit_at,
            budget=budget,
            seen={item.id: item.stamp for item in snapshot},
            kept=kept,
            evicted={item.id for item in evicted},
        )

    def _replan(self, now: datetime) -> None:
        """Under ``invalidate``: if wake changed the store since sleep's plan, plan again."""
        running = self._running
        if running is None or self._commit_protocol != "invalidate":
            return
        if {item.id: item.stamp for item in self.items} == running.seen:
            return
        self.stats["replans"] += 1
        # Scores already made are written back first, so the new plan does not ask for them again.
        scored = {item.id: item.importance for item in running.kept}
        for item in self.items:
            if item.importance is None and item.stamp == running.seen.get(item.id):
                item.importance = scored.get(item.id)
        self._running = self._snapshot_plan(now, running.commit_at, running.budget)

    def _plan(
        self, items: list[MemoryItem], now: datetime, budget_tokens: int
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        """What sleep decides for ``items``: ``(kept, evicted)``. Scores importance in place."""
        if self.policy != "scored":
            return evict(items, budget_tokens, KEYS[self.policy])
        if self.config.w_llm > 0 and items:
            score_importance(self._llm, items)
            if any(item.importance is None for item in items):
                self.failures["importance"] += 1  # retried at the next sleep
        return forget(items, budget_tokens, now, self.config)

    def _land(self, now: datetime, *, force: bool = False) -> None:
        """Commit the running sleep if it has finished by ``now``."""
        if self._running is None or (now < self._running.commit_at and not force):
            return
        self._replan(now)
        running = self._running
        self._running = None
        live = {item.id: item for item in self.items}
        changed = {
            i for i, item in live.items() if i in running.seen and item.stamp != running.seen[i]
        }
        if self._commit_protocol == "overwrite":
            written = {i for i in changed if live[i].version != running.seen[i][0]}
            self.stats["lost_writes"] += (
                sum(i not in running.seen for i in live)  # added meanwhile
                + len(written)
                + sum(i not in live for i in running.seen if i not in running.evicted)  # undeleted
            )
            self.stats["lost_recalls"] += sum(live[i].recalls - running.seen[i][1] for i in changed)
            self.stats["evicted_in_use"] += len(changed & running.evicted)
            self.stats["items_cut"] += len(running.evicted & live.keys())
            self.items = running.kept
        else:
            self.stats["aborted_evictions"] += len(changed & running.evicted)
            for item in running.kept:
                current = live.get(item.id)
                if current is not None and current.importance is None and item.id not in changed:
                    current.importance = item.importance
            gone = (running.evicted & live.keys()) - changed
            self.stats["items_cut"] += len(gone)
            self.items = [item for item in self.items if item.id not in gone]
        self.stats["commits_over_budget"] += self.store_tokens > running.budget
