"""Name -> memory module factory, so every condition is selected the same way from the CLI."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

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

MemoryFactory = Callable[[str, LLM], MemoryModule]

# How long a background sleep takes before its result lands, for the concurrent conditions.
SLEEP_DURATION = timedelta(minutes=30)


def _concurrent(policy: str, commit: str) -> MemoryFactory:
    name = f"evict-{policy}-concurrent-{commit}"
    return lambda user_id, llm: CacheMemory(
        llm, policy=policy, name=name, sleep_duration=SLEEP_DURATION, commit=commit
    )


CONDITIONS: dict[str, MemoryFactory] = {
    "none": lambda user_id, llm: NoMemory(),
    "recency": lambda user_id, llm: RecencyMemory(),
    "full": lambda user_id, llm: RecencyMemory("full", fixed_recall_budget=FULL_RECALL_BUDGET),
    "selfedit": lambda user_id, llm: SelfEditMemory(llm),
    # Condition C and its ablations (#7).
    "importance": lambda user_id, llm: RankedMemory(llm),
    "importance-llm-only": lambda user_id, llm: RankedMemory(
        llm, name="importance-llm-only", config=ImportanceConfig(w_behavior=0.0)
    ),
    "importance-no-llm": lambda user_id, llm: RankedMemory(
        llm, name="importance-no-llm", config=ImportanceConfig(w_llm=0.0)
    ),
    "importance-recall-only": lambda user_id, llm: RankedMemory(
        llm, name="importance-recall-only", rank_forget=False
    ),
    "importance-forget-only": lambda user_id, llm: RankedMemory(
        llm, name="importance-forget-only", rank_recall=False
    ),
    # One store, eviction policy the only thing that forgets (no sleep rewrite).
    "evict-oldest": lambda user_id, llm: CacheMemory(llm, policy="oldest"),
    "evict-lru": lambda user_id, llm: CacheMemory(llm, policy="lru"),
    "evict-lfu": lambda user_id, llm: CacheMemory(llm, policy="lfu"),
    "evict-scored": lambda user_id, llm: CacheMemory(llm, policy="scored"),
    # The LongMemEval harness on this benchmark: evicted notes are demoted to an archive that
    # recall still searches, recall is ranked by sentence embeddings, and three quarters of it
    # quotes the raw activity record.
    "evict-lru-archive-dense-record": lambda user_id, llm: CacheMemory(
        llm,
        policy="lru",
        name="evict-lru-archive-dense-record",
        archive=True,
        relevance=EmbeddingRelevance(),
        quote_scope="record",
        note_share=0.25,
        quotes_heading="From the activity those notes were written from:",
    ),
    # Ablation: the scored policy without recall frequency (importance x recency only).
    "evict-scored-no-recall": lambda user_id, llm: CacheMemory(
        llm, policy="scored", name="evict-scored-no-recall", config=ImportanceConfig()
    ),
    # The same stores writing triggers (what precedes a request) instead of activity habits.
    "selfedit-trigger": lambda user_id, llm: SelfEditMemory(
        llm, purpose="trigger", name="selfedit-trigger"
    ),
    **{
        f"evict-{policy}-trigger": lambda user_id, llm, policy=policy: CacheMemory(
            llm, policy=policy, name=f"evict-{policy}-trigger", purpose="trigger"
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
