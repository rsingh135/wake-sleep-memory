"""What history the answering model is shown: the seam between LongMemEval conditions.

A condition turns one question's sessions into the history text of the answer prompt, within
a token budget. The three here use no memory harness; a memory-backed condition reads the
sessions in order and returns what it recalls for the question.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from longmemeval.loader import Instance, Session
from memory.base import approx_tokens


class Condition(Protocol):
    name: str

    def history(self, instance: Instance, budget_tokens: int) -> str:
        """History text for the answer prompt, at most ``budget_tokens`` by ``approx_tokens``."""


def newest_that_fit(sessions: list[Session], budget_tokens: int) -> list[Session]:
    """The most recent whole sessions that fit the budget, oldest first.

    This is what a model does with no harness when the history outgrows its context: the
    oldest sessions fall off. A session that does not fit ends the walk, so the kept history
    is one unbroken recent stretch.
    """
    kept: list[Session] = []
    used = 0
    for session in reversed(sessions):
        cost = approx_tokens(session.render()) + 2
        if used + cost > budget_tokens:
            break
        kept.append(session)
        used += cost
    return kept[::-1]


def _render(sessions: list[Session]) -> str:
    return "\n\n".join(s.render() for s in sessions)


class NoHistory:
    """The question alone: what the model answers from nothing."""

    name = "none"

    def history(self, instance: Instance, budget_tokens: int) -> str:
        return ""


class FullHistory:
    """Every session in the prompt, the oldest dropped when they do not fit."""

    name = "full"

    def history(self, instance: Instance, budget_tokens: int) -> str:
        return _render(newest_that_fit(instance.sessions, budget_tokens))


class EvidenceOnly:
    """Only the sessions the dataset marks as evidence: perfect retrieval, the ceiling."""

    name = "evidence"

    def history(self, instance: Instance, budget_tokens: int) -> str:
        wanted = set(instance.answer_session_ids)
        return _render(
            newest_that_fit([s for s in instance.sessions if s.id in wanted], budget_tokens)
        )


CONDITIONS: dict[str, Callable[[], Condition]] = {
    "none": NoHistory,
    "full": FullHistory,
    "evidence": EvidenceOnly,
}
