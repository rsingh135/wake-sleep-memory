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

from pydantic import BaseModel

from harness.llm import LLM
from longmemeval.loader import Instance, Session
from memory.base import DecisionContext, approx_tokens
from memory.cache import (
    EXCERPT_TOKENS,
    CacheMemory,
    Passage,
    label_of,
    most_relevant,
    passages,
)
from memory.pages import PagesMemory
from memory.relevance import EmbeddingRelevance, KeywordRelevance, LexicalRelevance, Relevance
from memory.selfedit import SelfEditMemory

SESSIONS_HEADING = "Past conversations (oldest first)"
NOTES_HEADING = "Your notes from past conversations"
PASSAGES_HEADING = "Passages from past conversations (oldest first)"
# What a quote shown as an image costs of the recall budget, per token of its text. Measured
# on Qwen3.6 with harness.optical's rendering (scripts/optical_kill_test.py): 755 billed
# tokens for pages of 1,455 ruler tokens, so 0.52; rounded up so the images do not run over.
OPTICAL_QUOTE_COST = 0.55
# Verdana at 14px: 0.67 over the same pages (image patches by the billing rule, not billed).
OPTICAL_14PX_COST = 0.72
# 12px with one image per day and the day in text above each: 0.60 over the quotes drawn for
# 60 dev questions (patches by the billing rule plus the captions, not billed).
OPTICAL_BY_DAY_COST = 0.62
# The same layout at 14px, the smallest DeepSeek-V4.1-Flash reads back as well as text, on
# that model: 0.65 billed (images and captions, net of the prompt's text) over the quotes
# drawn for 40 dev questions. It bills small images at more than their share of pixels.
OPTICAL_DEEPSEEK_BY_DAY_COST = 0.68
# And at 8px, the smallest Kimi-K3.1-Pro reads back as well as text, on that model: 0.47
# billed over the quotes drawn for 12 dev questions.
OPTICAL_KIMI_BY_DAY_COST = 0.50


@dataclass(frozen=True)
class QuoteImages:
    """How a condition sends recalled quotes to the answering model as images of text.

    ``cost`` is what such a quote takes from the recall budget per token of its text, for
    this rendering on the model it was measured on. ``text_share`` of the room for quotes
    still goes to the most relevant ones as text. ``by_day`` draws one image per day of
    conversation with the day in text above it, so the dates, which a model misreads first,
    are exact. ``careful`` adds a line on reading the images to the prompt. ``max_images`` is
    the most images the model takes in one request; days share an image to stay within it."""

    cost: float = OPTICAL_QUOTE_COST
    px: int = 12
    text_share: float = 0.0
    by_day: bool = False
    careful: bool = False
    max_images: int = 8  # Qwen3.6 on the endpoint these were measured on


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


class MemoryTrace(BaseModel):
    """How far the evidence for one question got through the memory.

    The dataset marks the turns that carry the evidence. The memory reads turns in batches and
    records which batches each note was written from, so the trace follows the batches that
    hold an evidence turn. A note written from such a batch need not hold the evidence itself:
    the counts are an upper bound on what survived each stage. Only ``quoted_turns`` is exact.
    The marks are read here for the analysis only; the memory never sees them.
    """

    evidence_turns: int
    evidence_batches: int
    noted: int  # evidence batches a note was ever written from
    kept: int  # ... that still have a note in the store when the question is asked
    archived: int  # ... whose notes are all in the archive by then
    recalled: int  # ... with a note among those shown for the question
    quoted_turns: int  # evidence turns quoted from the raw record
    store_notes: int
    archived_notes: int
    shown_notes: int
    failed_writes: int  # note-writing replies that were unusable or cut off
    further_searches: int = 0  # searches the model asked for after seeing the first one
    # Evidence turns quoted only in the cheaper form (an image, or an excerpt), not whole.
    cheap_only_turns: int = 0

    @property
    def lost_at(self) -> str:
        """The first stage that not all of the evidence passed."""
        if not self.evidence_batches:
            return NO_EVIDENCE
        if self.noted < self.evidence_batches:
            return "never noted"
        if self.kept + self.archived < self.evidence_batches:
            return "noted, then dropped"
        if self.recalled < self.evidence_batches:
            return "kept, not recalled"
        return "recalled"


NO_EVIDENCE = "no evidence marked"
STAGES = ("never noted", "noted, then dropped", "kept, not recalled", "recalled", NO_EVIDENCE)


def _evidence_turns(instance: Instance) -> set[datetime]:
    """When the turns the dataset marks as evidence were said."""
    return {
        turn.start
        for session in instance.sessions
        for turn, said in zip(turns_of(session), session.turns, strict=True)
        if said.has_answer
    }


def recall_traced(
    memory: SelfEditMemory, instance: Instance, ctx: DecisionContext, budget_tokens: int
) -> tuple[str, MemoryTrace]:
    """Recall for ``instance``'s question, and say how far its evidence got."""
    # Where the notes are is read before the recall, which promotes archived notes it shows.
    held, archived = list(memory.items), list(getattr(memory, "archived", []))
    text = memory.recall(ctx, budget_tokens)
    evidence = _evidence_turns(instance)
    batches = {b for b, starts in memory.batches.items() if evidence.intersection(starts)}
    store = {b for item in held for b in item.sources}
    archive = {b for item in archived for b in item.sources}
    shown = {b for item in memory.last_shown for b in item.sources}
    quoted = {p.start for p in getattr(memory, "last_quoted", [])}
    cheap = {id(p) for p in getattr(memory, "last_cheap", [])}
    whole = {p.start for p in getattr(memory, "last_quoted", []) if id(p) not in cheap}
    trace = MemoryTrace(
        evidence_turns=len(evidence),
        evidence_batches=len(batches),
        noted=len(batches & memory.noted),
        kept=len(batches & store),
        archived=len(batches & archive - store),
        recalled=len(batches & shown),
        quoted_turns=len(evidence & quoted),
        store_notes=len(held),
        archived_notes=len(archived),
        shown_notes=len(memory.last_shown),
        failed_writes=memory.failures["extract"],
        further_searches=memory.stats["further_searches"],
        cheap_only_turns=len(evidence & quoted - whole),
    )
    return text, trace


class MemoryHarness:
    """The wake/sleep memory in place of the history: it reads every session in order,
    sleeping after each conversation, and the answering model sees only what it recalls for
    the question. ``budget_tokens`` is the recall budget; the store has its own."""

    heading = NOTES_HEADING

    def __init__(
        self,
        name: str,
        make_memory: Callable[[], SelfEditMemory],
        store_budget: int,
        *,
        oracle: bool = False,
        quotes_as_images: QuoteImages | None = None,
        show_work: bool = False,
    ) -> None:
        self.name = name
        self._make_memory = make_memory
        self._store_budget = store_budget
        self._oracle = oracle
        # How the answering model is sent recalled quotes as images of text; None: as text.
        self.quotes_as_images = quotes_as_images
        # The answer prompt ends by asking for the dated facts and the working before the
        # answer, and repeats that what the record does not say is not to be guessed.
        self.show_work = show_work

    def remember(self, instance: Instance) -> SelfEditMemory:
        memory = self._make_memory()
        if self._oracle:
            # Not a method: the bound on forgetting. Notes written from a batch that holds an
            # evidence turn are evicted last, which no policy without the answer key can do.
            evidence = _evidence_turns(instance)
            memory.protect = lambda item: any(  # type: ignore[attr-defined]
                t in evidence for b in item.sources for t in memory.batches.get(b, ())
            )
        for session in instance.sessions:
            for turn in turns_of(session):
                memory.observe(turn)
            memory.consolidate(session.date + timedelta(hours=1), self._store_budget)
        return memory

    def history(self, instance: Instance, budget_tokens: int) -> str:
        return self.recall(instance, budget_tokens)[0]

    def recall(self, instance: Instance, budget_tokens: int) -> tuple[str, MemoryTrace]:
        """What the memory recalls for the question, and how far the evidence got."""
        ctx = DecisionContext(
            instance.question_id, instance.question_date, recent=[], query=instance.question
        )
        return recall_traced(self.remember(instance), instance, ctx, budget_tokens)


class Retrieval:
    """Plain retrieval, no notes and no model calls: the passages of the whole history most
    relevant to the question, within the budget. The baseline a memory harness that quotes
    the raw record has to beat at the same budget; it cuts and quotes passages as the
    harness's archive does."""

    heading = PASSAGES_HEADING

    def __init__(self, name: str, relevance: Relevance) -> None:
        self.name = name
        self._relevance = relevance

    def history(self, instance: Instance, budget_tokens: int) -> str:
        candidates = [
            Passage(turn.start, k, label_of(turn), piece)
            for session in instance.sessions
            for turn in turns_of(session)
            for k, piece in enumerate(passages(turn.render()))
        ]
        chosen = most_relevant(self._relevance, instance.question, candidates, budget_tokens)
        return "\n".join(p.quote for p in sorted(chosen, key=lambda p: (p.start, p.index)))


class ConditionFactory(Protocol):
    """(llm, answering model, store budget, reasoning effort) -> condition. The no-harness
    ones use none of them."""

    def __call__(
        self, llm: LLM, model: str, store_budget: int, effort: str | None = None
    ) -> Condition: ...


def _memory(
    policy: str,
    *,
    archive: bool = False,
    dense: bool = False,
    record: bool = False,
    widen: bool = False,
    dated: bool = False,
    resolve: bool = False,
    again: bool = False,
    keyword: bool = False,
    oracle: bool = False,
    optical: QuoteImages | None = None,
    suffix: str = "",
    worked: bool = False,
    pages: bool = False,
    navigate: int = 0,
    excerpts: float = 0.0,
) -> ConditionFactory:
    """``dense`` ranks recall by sentence embeddings instead of character overlap. ``record``
    lets recall quote from the whole raw record, with a quarter of the budget for notes.
    ``widen`` lets the three best-ranked notes search the record too. ``dated`` shows notes
    oldest first with their dates. ``resolve`` has the notes work out relative dates ("three
    weeks ago") to a date when they are written. ``again`` shows the model what the first search
    found and lets it ask for up to two more searches before the recall is put together;
    ``keyword`` ranks those searches by keyword match (BM25) instead of by the measure the
    question is ranked by. ``optical`` sends quotes to the answering model as images of text,
    which cost it fewer tokens than the text does, so the same budget holds more quotes;
    ``suffix`` names the variant of it. ``worked`` ends the answer prompt by asking for the
    facts used and the working before the answer. ``pages`` has sleep file the notes onto
    pages by subject and recall show whole pages (:mod:`memory.pages`); ``navigate`` lets the
    model open up to that many of them from the index first. ``excerpts`` shows quotes at two
    resolutions: this share of the room for quotes holds the most relevant passages whole,
    and every passage after them is cut to the sentences that say most about the question."""
    name = "-".join(
        ["memory", policy]
        + ["archive"] * archive
        + ["dense"] * dense
        + ["record"] * record
        + ["widen"] * widen
        + ["dated"] * dated
        + ["resolve"] * resolve
        + ["again"] * again
        + ["keyword"] * keyword
        + ["oracle"] * oracle
        + ["pages"] * pages
        + ["nav"] * bool(navigate)
        + ["excerpts"] * bool(excerpts)
        + ["optical"] * (optical is not None)
        + [suffix] * bool(suffix)
        + ["worked"] * worked
    )
    recall: dict[str, object] = {}
    if dense:
        recall["relevance"] = EmbeddingRelevance()
    if record:
        recall |= {"quote_scope": "record", "note_share": 0.25}
    if widen:
        recall["widen"] = 3
    if dated:
        recall["dated"] = True
    if again:
        recall["search_again"] = 2
    if keyword:
        recall["search_relevance"] = KeywordRelevance()
    if optical:
        recall["quote_cost"] = optical.cost
        recall["full_quote_share"] = optical.text_share
    if navigate:
        recall["navigate"] = navigate
    if excerpts:
        recall |= {"full_quote_share": excerpts, "excerpt_tokens": EXCERPT_TOKENS}
    kind = PagesMemory if pages else CacheMemory

    def make(llm: LLM, model: str, store_budget: int, effort: str | None = None) -> Condition:
        return MemoryHarness(
            name,
            # The model under test also writes the notes, at the effort it answers with: the
            # harness gets no stronger model and no more thinking.
            lambda: kind(
                llm,
                policy=policy,
                purpose="chat-resolve" if resolve else "chat",
                model=model,
                effort=effort,
                batch_size=20,
                archive=archive,
                **recall,
            ),
            store_budget,
            oracle=oracle,
            quotes_as_images=optical,
            show_work=worked,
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
    # Recall ranked by sentence embeddings (needs the `embed` extra), and with quotes drawn
    # from the whole record instead of only the conversations behind the notes shown.
    "memory-lru-archive-dense": _memory("lru", archive=True, dense=True),
    "memory-lru-archive-dense-record": _memory("lru", archive=True, dense=True, record=True),
    # True forgetting (no archive) with the better recall: what the eviction policy costs,
    # and the most any policy could keep (an oracle that never evicts evidence notes).
    "memory-lru-archive-dense-record-resolve": _memory(
        "lru", archive=True, dense=True, record=True, resolve=True
    ),
    # Recall as a loop: the model sees what the question found and may search twice more.
    "memory-lru-archive-dense-record-again": _memory(
        "lru", archive=True, dense=True, record=True, again=True
    ),
    "memory-lru-archive-dense-record-again-keyword": _memory(
        "lru", archive=True, dense=True, record=True, again=True, keyword=True
    ),
    "memory-lru-dense": _memory("lru", dense=True),
    "memory-oldest-dense": _memory("oldest", dense=True),
    "memory-lru-dense-oracle": _memory("lru", dense=True, oracle=True),
    # No-delay additions to recall, alone and together.
    "memory-lru-archive-dense-record-widen": _memory(
        "lru", archive=True, dense=True, record=True, widen=True
    ),
    "memory-lru-archive-dense-record-dated": _memory(
        "lru", archive=True, dense=True, record=True, dated=True
    ),
    "memory-lru-archive-dense-record-widen-dated": _memory(
        "lru", archive=True, dense=True, record=True, widen=True, dated=True
    ),
    # The quotes sent as images of text, about twice as many of them for the same tokens.
    "memory-lru-archive-dense-record-optical": _memory(
        "lru", archive=True, dense=True, record=True, optical=QuoteImages()
    ),
    # A larger font: fewer extra quotes, each easier to read.
    "memory-lru-archive-dense-record-optical-14px": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=OPTICAL_14PX_COST, px=14),
        suffix="14px",
    ),
    # Notes filed onto pages by subject at sleep, and recalled a page at a time.
    "memory-lru-archive-dense-record-pages": _memory(
        "lru", archive=True, dense=True, record=True, pages=True
    ),
    # And the model opens pages from the index before the notes are laid out.
    "memory-lru-archive-dense-record-pages-nav": _memory(
        "lru", archive=True, dense=True, record=True, pages=True, navigate=3
    ),
    # Quotes at two resolutions: the most relevant passages whole in half the room for
    # quotes, and the passages after them cut to their most relevant sentences.
    "memory-lru-archive-dense-record-excerpts": _memory(
        "lru", archive=True, dense=True, record=True, excerpts=0.5
    ),
    # The most relevant quotes as text and only the rest as images, one image per day.
    "memory-lru-archive-dense-record-optical-head": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=OPTICAL_BY_DAY_COST, text_share=0.4, by_day=True, careful=True),
        suffix="head",
    ),
    # ``-optical-head`` as DeepSeek-V4.1-Flash needs it: 14px, at most 6 images a request.
    "memory-lru-archive-dense-record-optical-head-deepseek": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(
            cost=OPTICAL_DEEPSEEK_BY_DAY_COST,
            px=14,
            text_share=0.4,
            by_day=True,
            careful=True,
            max_images=6,
        ),
        suffix="head-deepseek",
    ),
    # And as Kimi-K3.1-Pro can take it: 8px.
    "memory-lru-archive-dense-record-optical-head-kimi": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(
            cost=OPTICAL_KIMI_BY_DAY_COST, px=8, text_share=0.4, by_day=True, careful=True
        ),
        suffix="head-kimi",
    ),
    # ``-optical-head`` with one of its three parts taken away, to tell which of them counts.
    # No text head: every quote is in an image.
    "memory-lru-archive-dense-record-optical-head-no-text": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=OPTICAL_BY_DAY_COST, by_day=True, careful=True),
        suffix="head-no-text",
    ),
    # No image per day: the images are filled top to bottom, which costs less (the constant
    # is the plain one), so this arm also quotes a little more.
    "memory-lru-archive-dense-record-optical-head-no-days": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(text_share=0.4, careful=True),
        suffix="head-no-days",
    ),
    # No line on reading the images exactly.
    "memory-lru-archive-dense-record-optical-head-no-line": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=OPTICAL_BY_DAY_COST, text_share=0.4, by_day=True),
        suffix="head-no-line",
    ),
    # The same quotes as the text condition, charged as text and sent as images: the prompt
    # is smaller, not the recall larger.
    "memory-lru-archive-dense-record-optical-same": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=1.0),
        suffix="same",
    ),
    "memory-lru-archive-dense-record-optical-14px-same": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=1.0, px=14),
        suffix="14px-same",
    ),
    "memory-lru-archive-dense-record-optical-same-worked": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=1.0),
        suffix="same",
        worked=True,
    ),
    # The pair that asks for the working: a model sent images answers in fewer words, and
    # with them works out fewer dates and admits less often that the record does not say.
    "memory-lru-archive-dense-record-worked": _memory(
        "lru", archive=True, dense=True, record=True, worked=True
    ),
    "memory-lru-archive-dense-record-optical-head-worked": _memory(
        "lru",
        archive=True,
        dense=True,
        record=True,
        optical=QuoteImages(cost=OPTICAL_BY_DAY_COST, text_share=0.4, by_day=True, careful=True),
        suffix="head",
        worked=True,
    ),
    # Plain retrieval over the raw history at the same budget: no notes, no model calls.
    "retrieval-lexical": lambda llm, model, store_budget, effort=None: Retrieval(
        "retrieval-lexical", LexicalRelevance()
    ),
    "retrieval-dense": lambda llm, model, store_budget, effort=None: Retrieval(
        "retrieval-dense", EmbeddingRelevance()
    ),
}
