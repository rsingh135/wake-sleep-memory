"""What history the answering model is shown: the seam between LongMemEval conditions.

A condition turns one question's sessions into the history text of the answer prompt, within
a token budget. ``none``, ``full`` and ``evidence`` use no memory harness; the ``memory-*``
conditions read the sessions in order and return what the harness recalls for the question.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from harness.llm import LLM
from longmemeval.loader import Instance, Session
from memory.base import DecisionContext, MemoryModule, approx_tokens
from memory.cache import CacheMemory

SESSIONS_HEADING = "Past conversations (oldest first)"
NOTES_HEADING = "Your notes from past conversations"


class Condition(Protocol):
    name: str
    heading: str  # what the history section of the answer prompt is called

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
    heading = SESSIONS_HEADING

    def history(self, instance: Instance, budget_tokens: int) -> str:
        return ""


class FullHistory:
    """Every session in the prompt, the oldest dropped when they do not fit."""

    name = "full"
    heading = SESSIONS_HEADING

    def history(self, instance: Instance, budget_tokens: int) -> str:
        return _render(newest_that_fit(instance.sessions, budget_tokens))


class EvidenceOnly:
    """Only the sessions the dataset marks as evidence: perfect retrieval, the ceiling."""

    name = "evidence"
    heading = SESSIONS_HEADING

    def history(self, instance: Instance, budget_tokens: int) -> str:
        wanted = set(instance.answer_session_ids)
        return _render(
            newest_that_fit([s for s in instance.sessions if s.id in wanted], budget_tokens)
        )


@dataclass(frozen=True)
class ChatTurn:
    """One turn of a conversation, as a memory module sees it."""

    start: datetime
    role: str
    content: str

    @property
    def label(self) -> str:
        """When the turn was said and by whom: what a quote from its middle has to repeat."""
        return f"{self.start:%Y-%m-%d %H:%M} | {self.role}"

    def render(self) -> str:
        return f"{self.label}: {self.content}"

    @property
    def query_text(self) -> str:
        return self.content


def turns_of(session: Session) -> list[ChatTurn]:
    """The session's turns in order; each a second after the last, so times keep the order."""
    return [
        ChatTurn(session.date + timedelta(seconds=i), t.role, t.content)
        for i, t in enumerate(session.turns)
    ]


class MemoryHarness:
    """The wake/sleep memory in place of the history: it reads every session in order,
    sleeping after each conversation, and the answering model sees only what it recalls for
    the question. ``budget_tokens`` is the recall budget; the store has its own."""

    heading = NOTES_HEADING

    def __init__(
        self, name: str, make_memory: Callable[[], MemoryModule], store_budget: int
    ) -> None:
        self.name = name
        self._make_memory = make_memory
        self._store_budget = store_budget

    def remember(self, instance: Instance) -> MemoryModule:
        memory = self._make_memory()
        for session in instance.sessions:
            for turn in turns_of(session):
                memory.observe(turn)
            memory.consolidate(session.date + timedelta(hours=1), self._store_budget)
        return memory

    def history(self, instance: Instance, budget_tokens: int) -> str:
        ctx = DecisionContext(
            instance.question_id, instance.question_date, recent=[], query=instance.question
        )
        return self.remember(instance).recall(ctx, budget_tokens)


class ConditionFactory(Protocol):
    """(llm, answering model, store budget, reasoning effort) -> condition. The no-harness
    ones use none of them."""

    def __call__(
        self, llm: LLM, model: str, store_budget: int, effort: str | None = None
    ) -> Condition: ...


def _memory(policy: str, *, archive: bool = False) -> ConditionFactory:
    name = f"memory-{policy}" + ("-archive" if archive else "")

    def make(llm: LLM, model: str, store_budget: int, effort: str | None = None) -> Condition:
        return MemoryHarness(
            name,
            # The model under test also writes the notes, at the effort it answers with: the
            # harness gets no stronger model and no more thinking.
            lambda: CacheMemory(
                llm,
                policy=policy,
                purpose="chat",
                model=model,
                effort=effort,
                batch_size=20,
                archive=archive,
            ),
            store_budget,
        )

    return make


CONDITIONS: dict[str, ConditionFactory] = {
    "none": lambda llm, model, store_budget, effort=None: NoHistory(),
    "full": lambda llm, model, store_budget, effort=None: FullHistory(),
    "evidence": lambda llm, model, store_budget, effort=None: EvidenceOnly(),
    # Our memory harness: notes written during the conversations, evicted to a store budget.
    "memory-lru": _memory("lru"),
    "memory-oldest": _memory("oldest"),
    # The same, but eviction demotes to an archive that recall can still reach, and recall
    # also quotes the raw conversation behind the notes it shows.
    "memory-lru-archive": _memory("lru", archive=True),
    "memory-oldest-archive": _memory("oldest", archive=True),
}
