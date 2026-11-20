"""R-rag: retrieve the past events most similar to the current moment (#9).

Every observed event is kept as its rendered line. At a decision, those lines are ranked by how
similar they are to the recent activity (multilingual sentence embeddings in real runs,
:class:`memory.relevance.EmbeddingRelevance`), and the ``top_k`` best that fit the recall budget
are listed in time order. Events already in the recent window are skipped, since the agent sees
them anyway. Sleep makes no LLM call: it drops the oldest lines until the store fits, as
``recency`` does, so the two differ only in which lines they recall.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime

from memory.base import DecisionContext, Observation, approx_tokens
from memory.relevance import EmbeddingRelevance, Relevance


class RagMemory:
    def __init__(self, relevance: Relevance | None = None, top_k: int = 5) -> None:
        self.name = "rag"
        self._relevance = relevance or EmbeddingRelevance()
        self._top_k = top_k
        self._lines: deque[tuple[datetime, str, int]] = deque()
        self._store_tokens = 0
        self.stats: Counter[str] = Counter()

    def observe(self, event: Observation) -> None:
        line = event.render()
        cost = approx_tokens(line) + 1
        self._lines.append((event.start, line, cost))
        self._store_tokens += cost

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        window_start = ctx.recent[0].start if ctx.recent else ctx.time
        past = [(line, cost) for start, line, cost in self._lines if start < window_start]
        if not past:
            return ""
        scores = self._relevance.scores(ctx.query_text, [line for line, _ in past])
        picked: list[int] = []
        used = 0
        for i in sorted(range(len(past)), key=lambda i: (-scores[i], i)):
            if len(picked) == self._top_k:
                break
            cost = past[i][1]
            if used + cost <= budget_tokens:  # a long event is skipped, not truncated
                picked.append(i)
                used += cost
        return "\n".join(past[i][0] for i in sorted(picked))

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], self._store_tokens)
        self.stats["sleeps_over_budget"] += self._store_tokens > budget_tokens
        while self._lines and self._store_tokens > budget_tokens:
            _, _, cost = self._lines.popleft()
            self._store_tokens -= cost
            self.stats["items_cut"] += 1

    @property
    def store_tokens(self) -> int:
        return self._store_tokens
