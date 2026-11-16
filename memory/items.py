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
    importance: float | None = None  # LLM-judged, 0..1; None until scored at sleep

    @property
    def tokens(self) -> int:
        return approx_tokens(self.text) + 1  # +1 for the line break, as in truncate_lines

    def reinforce(self, at: datetime) -> None:
        """Record new evidence for this item."""
        self.support += 1
        self.last_supported = max(self.last_supported, at)
        day = f"{at:%Y-%m-%d}"
        if day not in self.days:
            self.days.append(day)


def store_tokens(items: list[MemoryItem]) -> int:
    return sum(i.tokens for i in items)
