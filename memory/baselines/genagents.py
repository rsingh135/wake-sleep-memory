"""R-ga: Generative Agents memory retrieval (Park et al., 2023), the closest rival to C (#11).

Every observed event is a memory. Its importance is judged by the LLM with C's rubric and
model (:func:`memory.importance.score_importance`), in batches as events arrive, so the two
conditions differ in how importance is used, not in how it is judged. Recall follows the
paper: each memory gets recency + importance + relevance, each min-max normalized over the
candidates; recency decays by 0.995 per hour since the memory was created or last retrieved,
and retrieving a memory refreshes it. The best memories that fit the recall budget are listed
in time order. Unlike C there is no sleep and no forgetting: the store only grows.

Events still in the recent window are not candidates, since the agent sees them anyway, and
memories not yet scored (the last, partial batch) count as middling importance.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from harness.llm import LLM, SLEEP_MODEL
from memory.base import DecisionContext
from memory.importance import score_importance
from memory.items import MemoryItem, store_tokens
from memory.relevance import EmbeddingRelevance, Relevance
from pab.loader import Event

UNSCORED_IMPORTANCE = 0.5


def _normalized(values: Sequence[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in values]


def _text(event: Event) -> str:
    """What relevance is computed on: no timestamps, which would only add noise."""
    return f"{event.application} {event.window} {event.summary}"


class GenAgentsMemory:
    name = "genagents"

    def __init__(
        self,
        llm: LLM,
        relevance: Relevance | None = None,
        *,
        batch_size: int = 40,
        top_k: int | None = None,
        decay_per_hour: float = 0.995,
        model: str = SLEEP_MODEL,
    ) -> None:
        self._llm = llm
        self._relevance = relevance or EmbeddingRelevance()
        self._batch_size = batch_size
        self._top_k = top_k
        self._decay = decay_per_hour
        self._model = model
        self.items: list[MemoryItem] = []
        self._scored_text: dict[str, str] = {}
        self._last_access: dict[str, datetime] = {}
        self._pending: list[MemoryItem] = []

    @property
    def store_tokens(self) -> int:
        return store_tokens(self.items)

    def observe(self, event: Event) -> None:
        item = MemoryItem(
            id=f"e{len(self.items) + 1}",
            text=event.render(),
            created=event.start,
            last_supported=event.start,
            days=[event.day],
        )
        self.items.append(item)
        self._scored_text[item.id] = _text(event)
        self._last_access[item.id] = event.start
        self._pending.append(item)
        if len(self._pending) >= self._batch_size:
            score_importance(
                self._llm, self._pending, model=self._model, batch_size=self._batch_size
            )
            self._pending = []

    def importance(self, item: MemoryItem) -> float:
        return UNSCORED_IMPORTANCE if item.importance is None else item.importance

    def recency(self, item: MemoryItem, now: datetime) -> float:
        hours = max(0.0, (now - self._last_access[item.id]).total_seconds() / 3600)
        return self._decay**hours

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        window_start = ctx.recent[0].start if ctx.recent else ctx.time
        candidates = [m for m in self.items if m.created < window_start]
        if not candidates:
            return ""
        query = "\n".join(_text(e) for e in ctx.recent)
        relevance = self._relevance.scores(query, [self._scored_text[m.id] for m in candidates])
        recency = [self.recency(m, ctx.time) for m in candidates]
        importance = [self.importance(m) for m in candidates]
        total = [
            sum(parts)
            for parts in zip(
                _normalized(recency), _normalized(importance), _normalized(relevance), strict=True
            )
        ]
        picked: list[int] = []
        used = 0
        for i in sorted(range(len(candidates)), key=lambda i: (-total[i], i)):
            if self._top_k is not None and len(picked) == self._top_k:
                break
            cost = candidates[i].tokens
            if used + cost <= budget_tokens:  # a long memory is skipped, not truncated
                picked.append(i)
                used += cost
        for i in picked:
            self._last_access[candidates[i].id] = ctx.time
        return "\n".join(candidates[i].text for i in sorted(picked))

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        pass  # no sleep and no forgetting, as in the paper
