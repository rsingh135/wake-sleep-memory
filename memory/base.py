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


class Observation(Protocol):
    """Anything a memory module can be shown: a screen event, a chat turn.

    Memory modules use only these three members, so a new source of experience needs no
    change to them. An observation may also have a ``label`` (its time and speaker, the part
    of ``render`` before the content), which a store that quotes part of a long observation
    repeats on the quote; without one the quote carries the time alone.
    """

    start: datetime

    def render(self) -> str:
        """One line of agent-visible text, with its time."""

    @property
    def query_text(self) -> str:
        """The words to match stored memories against when this is the current activity."""


@dataclass(frozen=True)
class DecisionContext:
    """What the agent knows at a decision point (memory modules may use it as a query)."""

    user_id: str
    time: datetime
    recent: Sequence[Event]
    # An explicit question to recall for; without one the recent activity is the query.
    query: str | None = None

    @property
    def current(self) -> Event | None:
        return self.recent[-1] if self.recent else None

    @property
    def query_text(self) -> str:
        if self.query is not None:
            return self.query
        return "\n".join(e.query_text for e in self.recent)


class MemoryModule(Protocol):
    name: str

    def observe(self, event: Observation) -> None:
        """Called once per event, in time order."""

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        """Memory text for the decision prompt, at most ``budget_tokens`` long."""

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        """Sleep: reorganize stored memory to fit ``budget_tokens``."""


def approx_tokens(text: str) -> int:
    """Cheap, deterministic token estimate used for every budget.

    CJK characters (and fullwidth punctuation) count one token each; other text about four
    characters per token. It only has to be the same ruler for every condition, not exact:
    on the event logs it undercounts billed tokens about 3x (timestamps, paths and mixed
    scripts tokenize densely), so budgets are nominal, not API tokens.
    """
    cjk = sum(1 for ch in text if _is_cjk(ord(ch)))
    return cjk + (len(text) - cjk + 3) // 4


_CJK_RANGES = (
    (0x3000, 0x9FFF),  # CJK punctuation, kana, Ext A, unified ideographs
    (0xF900, 0xFAFF),  # compatibility ideographs
    (0xFF00, 0xFFEF),  # fullwidth forms: ， ： ！ （ ）
    (0x20000, 0x3134F),  # Ext B to G
)


def _is_cjk(code: int) -> bool:
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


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
