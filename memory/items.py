"""A distilled memory item: one short fact about the user, plus the bookkeeping that importance
ranking and forgetting need.

Controlled-memory conditions (B: self-editing, C: importance-ranked) store these instead of raw
event lines. The text should be a habit that helps predict *when* the user will want AI help and
*what kind*, e.g. "When drafting a report in WPS, often asks a chatbot to polish or translate
it." Timing statistics alone carry little signal on this data (see ``docs/results.md``).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from memory.base import approx_tokens


class MemoryItem(BaseModel):
    id: str
    text: str
    created: datetime
    last_supported: datetime  # last time an observation added evidence for it
    support: int = 1  # observations that added evidence for it
    days: list[str] = Field(default_factory=list)  # distinct days with evidence, "YYYY-MM-DD"
    recalls: int = 0  # times it was put in a decision prompt
    last_recalled: datetime | None = None
    importance: float | None = None  # LLM-judged, 0..1; None until scored at sleep
    version: int = 1  # bumped by every write to the item; a recall is a read and leaves it
    # Ids of the raw batches this item was written from, when the store keeps an archive.
    sources: list[str] = Field(default_factory=list)

    @property
    def line(self) -> str:
        """The item as it appears in a decision prompt."""
        return f"- {self.text}"

    @property
    def tokens(self) -> int:
        """Budget cost of :attr:`line`, counted the way ``truncate_lines`` counts it, so a set
        of items that fits a budget by ``tokens`` is never cut when rendered."""
        return approx_tokens(self.line) + 1  # +1 for the line break

    @property
    def last_access(self) -> datetime:
        """Last time the item was written or read: new evidence, or a recall into a decision."""
        if self.last_recalled is None:
            return self.last_supported
        return max(self.last_supported, self.last_recalled)

    def recalled(self, at: datetime) -> None:
        """Record that the item was put in a decision prompt at ``at``."""
        self.recalls += 1
        if self.last_recalled is None or at > self.last_recalled:
            self.last_recalled = at

    @property
    def stamp(self) -> tuple[int, int]:
        """What a holder of a copy compares to tell whether the item changed under it: the
        write version, and the recall count that eviction policies read."""
        return (self.version, self.recalls)

    def reinforce(self, at: datetime) -> None:
        """Record new evidence for this item (a write: the version moves on)."""
        self.version += 1
        self.support += 1
        self.last_supported = max(self.last_supported, at)
        day = f"{at:%Y-%m-%d}"
        if day not in self.days:
            self.days.append(day)


def store_tokens(items: list[MemoryItem]) -> int:
    return sum(i.tokens for i in items)
