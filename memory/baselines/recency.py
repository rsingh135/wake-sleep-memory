"""Recency baselines: remember raw event lines, recall the newest ones.

* ``recency`` (R-rec): the same recall and store budgets as every other condition; sleep drops
  the oldest lines until the store fits. No LLM involved.
* ``full`` (ceiling): keeps everything and recalls up to a very large budget, so the agent sees
  (nearly) its whole history. It answers "how much could memory help at all?".

Events already in the 5-minute window are not repeated in memory.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime

from memory.base import DecisionContext, approx_tokens
from pab.loader import Event


class RecencyMemory:
    def __init__(self, name: str = "recency", fixed_recall_budget: int | None = None) -> None:
        self.name = name
        self._fixed_recall = fixed_recall_budget
        self._lines: deque[tuple[datetime, str, int]] = deque()
        self._store_tokens = 0

    def observe(self, event: Event) -> None:
        line = event.render()
        cost = approx_tokens(line) + 1
        self._lines.append((event.start, line, cost))
        self._store_tokens += cost

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        budget = self._fixed_recall or budget_tokens
        window_start = ctx.recent[0].start if ctx.recent else ctx.time
        picked: list[str] = []
        used = 0
        for start, line, cost in reversed(self._lines):
            if start >= window_start:
                continue  # already shown as recent activity
            if used + cost > budget:
                break
            picked.append(line)
            used += cost
        return "\n".join(reversed(picked))

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        if self._fixed_recall is not None:
            return  # the ceiling never forgets
        while self._lines and self._store_tokens > budget_tokens:
            _, _, cost = self._lines.popleft()
            self._store_tokens -= cost

    @property
    def store_tokens(self) -> int:
        return self._store_tokens
