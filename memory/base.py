"""The one seam between conditions: a memory module the wake/sleep runner drives.

The runner guarantees causality: ``observe`` is only called with events that started before
every later ``recall``; ``consolidate`` (sleep) runs at day boundaries and long idle gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from pab.loader import Event


@dataclass(frozen=True)
class DecisionContext:
    """What the agent knows at a decision point (memory modules may use it as a query)."""

    user_id: str
    time: datetime
    recent: Sequence[Event]

    @property
    def current(self) -> Event | None:
        return self.recent[-1] if self.recent else None


class MemoryModule(Protocol):
    name: str

    def observe(self, event: Event) -> None:
        """Called once per event, in time order."""

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        """Memory text for the decision prompt, at most ``budget_tokens`` long."""

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        """Sleep: reorganize stored memory to fit ``budget_tokens``."""


def approx_tokens(text: str) -> int:
    """Cheap, deterministic token estimate used for every budget.

    CJK characters count about one token each; other text about four characters per token.
    It only has to be the same ruler for every condition, not exact.
    """
    cjk = sum(1 for ch in text if "　" <= ch <= "鿿" or "豈" <= ch <= "﫿")
    return cjk + (len(text) - cjk + 3) // 4


def truncate_lines(lines: Sequence[str], budget_tokens: int) -> str:
    """Keep whole lines, in order, until the budget is used."""
    kept: list[str] = []
    used = 0
    for line in lines:
        cost = approx_tokens(line) + 1
        if used + cost > budget_tokens:
            break
        kept.append(line)
        used += cost
    return "\n".join(kept)


class NoMemory:
    """Condition A0: zero-shot, nothing remembered."""

    name = "none"

    def observe(self, event: Event) -> None:
        pass

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        return ""

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        pass
