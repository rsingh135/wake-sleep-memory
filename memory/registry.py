"""Name -> memory module factory, so every condition is selected the same way from the CLI."""

from __future__ import annotations

from datetime import timedelta
from typing import Protocol

from harness.llm import LLM
from memory.base import MemoryModule, NoMemory
from memory.baselines.recency import RecencyMemory
from memory.cache import COMMITS, CacheMemory
from memory.importance import ImportanceConfig
from memory.ranked import RankedMemory
from memory.relevance import EmbeddingRelevance
from memory.selfedit import SelfEditMemory

# Recall cap for the keep-everything ceiling: long histories still fit the decision model.
FULL_RECALL_BUDGET = 150_000


class MemoryFactory(Protocol):
    """(user id, llm, note-writing model, reasoning effort) -> memory. Note-taking memories
    write their notes with ``model`` at ``effort`` (and run search-again calls with them);
    left out, they keep their defaults, so earlier runs are unchanged. Sleep rewrites and
    importance scoring (``selfedit``, ``importance*``, ``evict-scored*``) stay with the sleep
    model. Memories that write no notes use neither."""

    def __call__(
        self, user_id: str, llm: LLM, model: str | None = None, effort: str | None = None
    ) -> MemoryModule: ...


# How long a background sleep takes before its result lands, for the concurrent conditions.
SLEEP_DURATION = timedelta(minutes=30)


def _concurrent(policy: str, commit: str) -> MemoryFactory:
    name = f"evict-{policy}-concurrent-{commit}"
    return lambda user_id, llm, model=None, effort=None: CacheMemory(
        llm,
        policy=policy,
        name=name,
        sleep_duration=SLEEP_DURATION,
        commit=commit,
        model=model,
        effort=effort,
    )


CONDITIONS: dict[str, MemoryFactory] = {
    "none": lambda user_id, llm, model=None, effort=None: NoMemory(),
    "recency": lambda user_id, llm, model=None, effort=None: RecencyMemory(),
    "full": lambda user_id, llm, model=None, effort=None: RecencyMemory(
        "full", fixed_recall_budget=FULL_RECALL_BUDGET
    ),
    "selfedit": lambda user_id, llm, model=None, effort=None: SelfEditMemory(
        llm, model=model, effort=effort
    ),
    # Condition C and its ablations (#7).
    "importance": lambda user_id, llm, model=None, effort=None: RankedMemory(
        llm, model=model, effort=effort
    ),
    "importance-llm-only": lambda user_id, llm, model=None, effort=None: RankedMemory(
        llm,
        name="importance-llm-only",
        config=ImportanceConfig(w_behavior=0.0),
        model=model,
        effort=effort,
    ),
    "importance-no-llm": lambda user_id, llm, model=None, effort=None: RankedMemory(
        llm,
        name="importance-no-llm",
        config=ImportanceConfig(w_llm=0.0),
        model=model,
        effort=effort,
    ),
    "importance-recall-only": lambda user_id, llm, model=None, effort=None: RankedMemory(
        llm, name="importance-recall-only", rank_forget=False, model=model, effort=effort
    ),
    "importance-forget-only": lambda user_id, llm, model=None, effort=None: RankedMemory(
        llm, name="importance-forget-only", rank_recall=False, model=model, effort=effort
    ),
    # One store, eviction policy the only thing that forgets (no sleep rewrite).
    **{
        f"evict-{policy}": lambda user_id, llm, model=None, effort=None, policy=policy: CacheMemory(
            llm, policy=policy, model=model, effort=effort
        )
        for policy in ("oldest", "lru", "lfu", "scored")
    },
    # The LongMemEval harness on this benchmark: evicted notes are demoted to an archive that
    # recall still searches, recall is ranked by sentence embeddings, and three quarters of it
    # quotes the raw activity record.
    "evict-lru-archive-dense-record": lambda user_id, llm, model=None, effort=None: CacheMemory(
        llm,
        policy="lru",
        name="evict-lru-archive-dense-record",
        archive=True,
        relevance=EmbeddingRelevance(),
        quote_scope="record",
        note_share=0.25,
        quotes_heading="From the activity those notes were written from:",
        model=model,
        effort=effort,
    ),
    # Ablation: the scored policy without recall frequency (importance x recency only).
    "evict-scored-no-recall": lambda user_id, llm, model=None, effort=None: CacheMemory(
        llm,
        policy="scored",
        name="evict-scored-no-recall",
        config=ImportanceConfig(),
        model=model,
        effort=effort,
    ),
    # The same stores writing triggers (what precedes a request) instead of activity habits.
    "selfedit-trigger": lambda user_id, llm, model=None, effort=None: SelfEditMemory(
        llm, purpose="trigger", name="selfedit-trigger", model=model, effort=effort
    ),
    **{
        f"evict-{policy}-trigger": lambda user_id, llm, model=None, effort=None, policy=policy: (
            CacheMemory(
                llm,
                policy=policy,
                name=f"evict-{policy}-trigger",
                purpose="trigger",
                model=model,
                effort=effort,
            )
        )
        for policy in ("oldest", "lru", "scored")
    },
    # Sleep as a background job sharing the store with wake; use with --sleep-interval.
    **{
        f"evict-{policy}-concurrent-{commit}": _concurrent(policy, commit)
        for policy in ("lru", "scored")
        for commit in COMMITS
    },
}
