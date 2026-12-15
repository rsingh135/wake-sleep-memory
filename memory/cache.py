"""The memory store as a fixed-capacity cache: one store, one swappable eviction policy.

Wake is B's (:class:`memory.selfedit.SelfEditMemory`): the same batched extraction writes the
same notes for every policy. What differs from B is sleep. There is no LLM rewrite: when the
store is over its token capacity, the eviction policy alone decides what is forgotten, so two
policies given the same day differ only in which notes they drop. (B's rewrite is told the
budget and compresses to it, which made the LLM do most of the forgetting in B and C alike;
``selfedit`` stays as that "summarise to fit" baseline.)

A recall into a decision is a cache hit: it bumps the note's ``recalls`` and ``last_recalled``.
A write (the note is added, or gains evidence) also counts as an access, otherwise a new note
would be the first one evicted. Recall order is relevance only, the same for every policy, so
the counts a policy reads are not shaped by that policy's own ranking.

Policies, each evicting until the store fits:

* ``oldest``: first in, first out, by creation time.
* ``lru``: least recently accessed (written or recalled).
* ``lfu``: fewest accesses (writes plus recalls); ties go to the least recent.
* ``scored``: lowest ``importance x recency`` per token (:func:`memory.importance.forget`),
  where importance mixes the LLM rubric score, observed evidence and recall frequency, and a
  recall refreshes recency.

Capacity is enforced at sleep, where the runner supplies the budget; during the day the store
can run over by what that day's activity wrote.

**Concurrent sleep.** With ``sleep_duration`` above zero, sleep is a background job: it plans
on a snapshot taken when it starts and its result lands ``sleep_duration`` later, while wake
keeps writing notes and recalling them. Wake and sleep are then two agents sharing one store,
and each note carries a version (bumped by every write) so a copy can be told from the live
note. How the result is committed is the coherence protocol:

* ``overwrite``: the store becomes what sleep planned, as when a consolidation job rewrites a
  memory file whole. Notes wake added or changed meanwhile are lost, and so are its recall
  counts; a note wake deleted comes back.
* ``validate``: compare-and-swap per note. An eviction is applied only if the note's stamp
  (version and recall count) is what the snapshot saw; otherwise wake's newer state wins and
  the eviction is dropped. Notes added meanwhile stay. The store can end over capacity until
  the next sleep.

* ``invalidate``: a write or recall by wake invalidates sleep's copy of that note, and sleep
  plans again on the live store before wake's next read and before it lands. Nothing is lost
  and the store lands within capacity; the price is the extra planning (``replans``), which
  for the scored policy can mean extra importance calls. The landing time is not pushed back.

``stats`` counts what went wrong or was prevented: ``stale_reads`` (wake recalled a note the
running sleep had already chosen to evict), ``evicted_in_use`` (such a note was then evicted
anyway), ``lost_writes``, ``lost_recalls``, ``aborted_evictions`` and ``commits_over_budget``.

**Archive.** With ``archive=True`` the store is the first of two levels. A note evicted at sleep
is demoted to the archive instead of deleted, and each raw batch is kept, split into passages.
Wake still reads and edits the store only, so the store's size stays the cost of every wake
call. Recall ranks the store and the archive together, quotes the passages behind the notes it
shows, and promotes a demoted note it shows back into the store. No note is ever dropped from
both levels. A demoted note is frozen: wake cannot update or delete it, so the archive can hold
a fact the store has since corrected. ``stats`` adds ``demotions`` and ``promotions``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

from harness.llm import LLM
from memory.base import DecisionContext, Observation, approx_tokens
from memory.importance import ImportanceConfig, forget, score_importance
from memory.items import MemoryItem, store_tokens
from memory.relevance import Relevance, scores_many
from memory.selfedit import SelfEditMemory, _finished

# Sort keys: the item with the smallest key is evicted first.
EvictionKey = Callable[[MemoryItem], Any]

KEYS: dict[str, EvictionKey] = {
    "oldest": lambda i: (i.created, i.id),
    "lru": lambda i: (i.last_access, i.id),
    "lfu": lambda i: (i.support + i.recalls, i.last_access, i.id),
}
POLICIES = (*KEYS, "scored")

# The scored policy's default: recall frequency weighs as much as the rubric score and the
# observed evidence together. Fixed before any run; not tuned on data.
SCORED = ImportanceConfig(w_recall=1.0)


def evict(
    items: Sequence[MemoryItem], budget_tokens: int, key: EvictionKey
) -> tuple[list[MemoryItem], list[MemoryItem]]:
    """Evict in ``key`` order until the rest fit. Returns ``(kept, evicted)``, kept in order."""
    used = store_tokens(list(items))
    gone: set[str] = set()
    for item in sorted(items, key=key):
        if used <= budget_tokens:
            break
        gone.add(item.id)
        used -= item.tokens
    return [i for i in items if i.id not in gone], [i for i in items if i.id in gone]


COMMITS = ("overwrite", "validate", "invalidate")

# With an archive, recall spends up to this share of its budget on notes before it adds
# passages of the raw record the notes were written from; what is left goes to more notes.
NOTE_SHARE = 0.5
PASSAGE_TOKENS = 120
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass(frozen=True)
class Passage:
    """A short stretch of the raw record, kept so details a note left out can be read back."""

    start: datetime
    index: int  # position within its observation; the first piece opens with the label
    label: str  # when the observation happened and, if it says, who or where
    text: str
    inner: bool = False  # an excerpt that starts after the opening of its piece

    @property
    def quote(self) -> str:
        """The passage as recall shows it. A later piece of a long observation repeats the
        label, so a quote from the middle of a turn still says when it was said and by whom."""
        opens = self.index == 0 and not self.inner
        return f"> {self.text}" if opens else f"> {self.label}: … {self.text}"


def label_of(event: Observation) -> str:
    """The observation's own ``label`` (a chat turn's time and speaker) or else its time."""
    return getattr(event, "label", None) or f"{event.start:%Y-%m-%d %H:%M}"


def _sentences(text: str, limit: int) -> list[str]:
    """Lines and sentences of ``text``; one longer than ``limit`` is cut between words."""
    parts: list[str] = []
    for part in (p for line in text.splitlines() for p in _SENTENCE_END.split(line) if p.strip()):
        if approx_tokens(part) <= limit:
            parts.append(part)
            continue
        current = ""
        for word in part.split():
            if current and approx_tokens(f"{current} {word}") > limit:
                parts.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        parts.append(current)
    return parts


def passages(text: str, limit: int = PASSAGE_TOKENS) -> list[str]:
    """Split one rendered observation into pieces of at most ``limit`` tokens, on line breaks
    and sentence ends where there are any, so a long turn can be quoted in part. Only a single
    word longer than ``limit`` makes a longer piece."""
    pieces: list[str] = []
    current = ""
    for part in _sentences(text, limit):
        if current and approx_tokens(current + " " + part) > limit:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        pieces.append(current)
    return pieces


# A quote at low resolution: the sentences of a passage that say most about the question.
EXCERPT_TOKENS = 30
CUT = " …"


def excerpt(relevance: Relevance, query: str, passage: Passage, limit: int) -> Passage:
    """``passage`` cut down to about ``limit`` tokens: its sentence most relevant to
    ``query``, then the sentences after and before it while they fit. The words are the
    record's own and the label stays, so an excerpt is a shorter quote, not a summary. A
    passage that already fits is returned as it is."""
    if approx_tokens(passage.text) <= limit:
        return passage
    parts = _sentences(passage.text, limit)
    scores = relevance.scores(query, parts)
    first = last = max(range(len(parts)), key=lambda i: scores[i])

    def fits(a: int, b: int) -> bool:
        return approx_tokens(" ".join(parts[a : b + 1])) <= limit

    while last + 1 < len(parts) and fits(first, last + 1):
        last += 1
    while first > 0 and fits(first - 1, last):
        first -= 1
    text = " ".join(parts[first : last + 1]) + CUT * (last + 1 < len(parts))
    return replace(passage, text=text, inner=first > 0)


QUOTE_SCOPES = ("shown", "record")
QUOTES_HEADING = "From the conversations those notes were written from:"
# Above the quotes that reach the model in a cheaper form than text, when only some do.
MORE_QUOTES_HEADING = "More from those conversations:"
# Above the quotes that are cut down to excerpts.
EXCERPTS_HEADING = "Shorter excerpts from other parts of those conversations:"


def _in_turns(orders: Sequence[Sequence[int]]) -> list[int]:
    """One ranking from several: the best of each in turn, then the second best of each."""
    merged: list[int] = []
    seen: set[int] = set()
    for rank in range(max((len(order) for order in orders), default=0)):
        for order in orders:
            if rank < len(order) and order[rank] not in seen:
                seen.add(order[rank])
                merged.append(order[rank])
    return merged


def most_relevant(
    relevance: Relevance,
    query: str,
    candidates: Sequence[Passage],
    budget_tokens: int,
    also: Sequence[str] = (),
    searches: Sequence[str] = (),
    search_relevance: Relevance | None = None,
    full_tokens: int = 0,
    rest_cost: float = 1.0,
    shorter: Callable[[Passage], Passage] | None = None,
) -> list[Passage]:
    """The passages most relevant to ``query`` whose quotes fit the budget, best first.

    A quote costs its tokens, unless ``rest_cost`` is below 1: then the best quotes cost
    their tokens until ``full_tokens`` are spent on them (:func:`full_cost` says how many
    quotes that is), and each quote after them costs ``rest_cost`` of its tokens. With
    ``shorter``, each quote after them is replaced by ``shorter`` of it and costs what that
    takes: the best passages whole, the rest cut down.

    ``also`` widens the search without another model call: a passage's score is its relevance
    to the query plus its mean relevance to these texts (the notes recall ranked highest), so
    a passage about what a matching note says can be found though the question's own words
    miss it. With embeddings this is searching with the sum of the two vectors, the
    relevance feedback of classic retrieval.

    ``searches`` are further queries, each searched on its own: the query and each of them
    take turns picking their next best passage, so a search for one part of the question is
    not crowded out by the passages that match the question as a whole. A search stops at its
    first passage that has no relevance or does not fit. ``search_relevance`` ranks the
    further searches by another measure than the query's, a keyword search for one."""
    if not candidates:
        return []
    texts = [p.text for p in candidates]
    if search_relevance is None or not searches:
        rows = scores_many(relevance, [query, *searches, *also], texts)
        asked, widened = rows[: 1 + len(searches)], rows[1 + len(searches) :]
    else:
        rows = scores_many(relevance, [query, *also], texts)
        asked = [rows[0], *scores_many(search_relevance, searches, texts)]
        widened = rows[1:]
    ranked: list[list[int]] = []
    for scores in asked:
        if also:
            scores = [s + sum(r[i] for r in widened) / len(also) for i, s in enumerate(scores)]
        order = sorted(range(len(candidates)), key=lambda i, scores=scores: -scores[i])
        ranked.append([i for i in order if scores[i] > 0])
    chosen: list[Passage] = []
    taken: set[int] = set()
    spent = 0.0
    # Tokens of quotes at full cost; None: all are.
    at_full = 0 if rest_cost < 1 or shorter is not None else None
    open_ = [iter(order) for order in ranked]
    while open_:
        for search in list(open_):
            i = next((i for i in search if i not in taken), None)
            passage = candidates[i] if i is not None else None
            tokens = approx_tokens(passage.quote) + 1 if passage is not None else 0
            full = at_full is None or at_full + tokens <= full_tokens
            if passage is not None and not full and shorter is not None:
                passage = shorter(passage)
                tokens = approx_tokens(passage.quote) + 1
            cost = tokens if full else tokens * rest_cost
            if passage is None or spent + cost > budget_tokens:
                open_.remove(search)
                continue
            taken.add(i)
            chosen.append(passage)
            spent += cost
            if at_full is not None:
                # The first quote that does not fit at full cost ends them: the full-cost
                # quotes are the best ones, not whichever later ones happen to be short.
                at_full = at_full + tokens if full else full_tokens
    return chosen


def full_cost(quoted: Sequence[Passage], full_tokens: int) -> int:
    """How many of ``quoted`` (best first, as :func:`most_relevant` returns them) fit in
    ``full_tokens``: the quotes it charged in full when the rest cost less."""
    spent = 0
    for count, passage in enumerate(quoted):
        spent += approx_tokens(passage.quote) + 1
        if spent > full_tokens:
            return count
    return len(quoted)


SEARCH_SYSTEM = (
    "You search an assistant's memory for what it needs to answer a question: the notes it "
    "wrote and quotes from the record they were written from. You do not answer the question."
)


def _searches(text: str, limit: int) -> list[str]:
    """The search queries in a reply: one per line, without list marks; none for NONE."""
    found: list[str] = []
    for line in text.splitlines():
        query = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip().strip("\"'`").strip()
        if query and query.upper().rstrip(".") != "NONE" and query not in found:
            found.append(query)
    return found[:limit]


@dataclass
class _RunningSleep:
    """A sleep that has planned on a snapshot and not yet committed."""

    commit_at: datetime
    budget: int
    seen: dict[str, tuple[int, int]]  # note id -> stamp when the snapshot was taken
    kept: list[MemoryItem]  # the planned store (copies, with any new importance scores)
    evicted: set[str]
    archived: frozenset[str]  # ids in the archive at the snapshot


class CacheMemory(SelfEditMemory):
    def __init__(
        self,
        llm: LLM,
        *,
        policy: str,
        name: str | None = None,
        config: ImportanceConfig | None = None,
        sleep_duration: timedelta = timedelta(0),
        commit: str = "validate",
        archive: bool = False,
        note_share: float = NOTE_SHARE,
        quote_scope: str = "shown",
        widen: int = 0,
        dated: bool = False,
        search_again: int = 0,
        search_relevance: Relevance | None = None,
        quotes_heading: str = QUOTES_HEADING,
        quote_cost: float = 1.0,
        full_quote_share: float = 0.0,
        excerpt_tokens: int = 0,
        **selfedit_kwargs: Any,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown eviction policy {policy!r}; one of {', '.join(POLICIES)}")
        if commit not in COMMITS:
            raise ValueError(f"unknown commit protocol {commit!r}; one of {', '.join(COMMITS)}")
        super().__init__(llm, **selfedit_kwargs)
        self.policy = policy
        self.name = name or f"evict-{policy}"
        self.config = config or SCORED
        self._sleep_duration = sleep_duration
        self._commit_protocol = commit
        self._running: _RunningSleep | None = None
        # Archive: eviction demotes a note instead of deleting it, and the raw record is kept
        # in passages. The store stays the working set (what every wake call reads and can
        # edit); the archive is only reached by recall, and a demoted note that is recalled
        # is promoted back, as a hit in a lower cache level would be.
        self._archive = archive
        # Recall with an archive: the share of the budget notes get before quotes, and where
        # quotes may come from: the batches behind the notes shown, or the whole record.
        if quote_scope not in QUOTE_SCOPES:
            raise ValueError(f"unknown quote scope {quote_scope!r}; one of {QUOTE_SCOPES}")
        self._note_share = note_share
        self._quote_scope = quote_scope
        # ``widen``: this many of the best-ranked notes also search the raw record (see
        # :func:`most_relevant`). ``dated``: notes are shown oldest first, each with the
        # date of the conversations it was written from, as quotes already are.
        self._widen = widen
        self._dated = dated
        # ``search_again``: after the first search the model is shown what it found and may
        # ask for up to this many further searches, for what the question needs and the first
        # search missed. One more model call per recall; the recall keeps its budget.
        # ``search_relevance`` ranks those further searches, when they should be ranked by
        # another measure than the question is (a keyword search of the model's own words).
        self._search_again = search_again
        self._search_relevance = search_relevance
        # The line recall puts above its quotes; it should name what the record is made of.
        self._quotes_heading = quotes_heading
        # What a quote takes from the recall budget, per token of its text. Below 1 when the
        # quotes reach the model in a cheaper form than text (as images: harness.optical), so
        # the same budget holds more of them. ``full_quote_share`` of the room for quotes
        # still goes to the most relevant ones at full cost, to be sent as text: recall puts
        # those first and the cheaper ones under MORE_QUOTES_HEADING, and ``last_cheap`` is
        # the cheaper ones.
        if not 0 < quote_cost <= 1:
            raise ValueError(f"quote_cost must be above 0 and at most 1, not {quote_cost}")
        if not 0 <= full_quote_share < 1:
            raise ValueError(f"full_quote_share must be in [0, 1), not {full_quote_share}")
        if full_quote_share and quote_cost == 1 and not excerpt_tokens:
            raise ValueError("full_quote_share needs a quote_cost below 1 or excerpt_tokens")
        if excerpt_tokens and (quote_cost < 1 or not full_quote_share):
            raise ValueError("excerpt_tokens needs a full_quote_share and a quote_cost of 1")
        self._quote_cost = quote_cost
        self._full_quote_share = full_quote_share
        # Quotes at two resolutions: ``full_quote_share`` of the room for quotes goes to the
        # most relevant passages whole, and every passage after them is cut to an excerpt of
        # about this many tokens (see :func:`excerpt`), so the rest of the room holds several
        # times as many. The excerpts come last under EXCERPTS_HEADING and are ``last_cheap``.
        self._excerpt_tokens = excerpt_tokens
        self._more_heading = EXCERPTS_HEADING if excerpt_tokens else MORE_QUOTES_HEADING
        # For studies only: notes this marks are evicted last, whatever the policy. An oracle
        # that knows which notes a later question needs gives the most any policy could keep.
        self.protect: Callable[[MemoryItem], bool] | None = None
        self.archived: list[MemoryItem] = []
        self.raw: dict[str, list[Passage]] = {}
        self.last_quoted: list[Passage] = []  # raw passages the last recall quoted
        self.last_cheap: list[Passage] = []  # those of them charged at quote_cost

    # --- wake: every entry point first lands a sleep that has finished by then --------------

    def observe(self, event: Observation) -> None:
        self._land(event.start)
        super().observe(event)

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        self._land(ctx.time)
        self._replan(ctx.time)
        if not self._archive:
            return super().recall(ctx, budget_tokens)
        return self._recall_with_archive(ctx, budget_tokens)

    def _read(self, batch: list[Observation]) -> None:
        if self._archive and self._batch_id:
            self.raw[self._batch_id] = [
                Passage(e.start, k, label_of(e), piece)
                for e in batch
                for k, piece in enumerate(passages(e.render()))
            ]
        super()._read(batch)

    def _demote(self, items: Sequence[MemoryItem]) -> None:
        if self._archive:
            self.archived.extend(items)
            self.stats["demotions"] += len(items)

    def _span(self, item: MemoryItem) -> tuple[datetime, datetime] | None:
        """When the conversations a note was written from took place: first and last."""
        starts = [t for b in item.sources for t in self.batches.get(b, ())]
        return (min(starts), max(starts)) if starts else None

    def _line(self, item: MemoryItem) -> str:
        """A note as recall shows it: with its date, or dates, when notes are dated."""
        span = self._span(item) if self._dated else None
        if span is None:
            return item.line
        first, last = (f"{t:%Y-%m-%d}" for t in span)
        when = first if first == last else f"{first} to {last}"
        return f"- [{when}] {item.text}"

    def _recall_with_archive(self, ctx: DecisionContext, budget_tokens: int) -> str:
        """Notes from the store and the archive ranked together, then passages of the raw
        record behind the notes shown, ranked against the same query."""
        query = ctx.query_text
        self.last_quoted, self.last_cheap = [], []
        if not self.items and not self.archived:
            self.last_shown = []
            return ""
        shown, quoted, cheap = self._search(query, (), budget_tokens)
        if self._search_again:
            found = self._found(shown, quoted, cheap, ctx.time)
            searches = self._ask_what_is_missing(query, found)
            if searches:
                shown, quoted, cheap = self._search(query, searches, budget_tokens)

        archived_ids = {item.id for item in self.archived}
        promoted = [item for item in shown if item.id in archived_ids]
        if promoted:
            promoted_ids = {item.id for item in promoted}
            self.archived = [item for item in self.archived if item.id not in promoted_ids]
            self.items.extend(promoted)
            self.stats["promotions"] += len(promoted)
            self._changed = True
        self._show(shown, ctx.time)
        self.last_quoted, self.last_cheap = list(quoted), list(cheap)
        return self._found(shown, quoted, cheap, ctx.time)

    def _search(
        self, query: str, searches: Sequence[str], budget_tokens: int
    ) -> tuple[list[MemoryItem], list[Passage], list[Passage]]:
        """The notes and the raw passages a recall would show for ``query``, and for further
        ``searches`` taking turns with it; last, those of the passages charged at the lower
        ``quote_cost``. Changes nothing: what is shown is counted, and promoted, by the
        recall."""
        by = self._search_relevance
        ranked = self._ranked(query, searches)
        shown: list[MemoryItem] = []
        used = self._take_notes(ranked, shown, 0, int(budget_tokens * self._note_share))
        if self._quote_scope == "record":
            batches = set(self.raw)
        else:
            batches = {b for item in shown for b in item.sources}
        candidates = [p for b in sorted(batches) for p in self.raw.get(b, [])]
        room = budget_tokens - used - approx_tokens(self._quotes_heading) - 1
        also = [item.text for item in ranked[: self._widen]]
        if self._full_quote_share:
            room -= approx_tokens(self._more_heading) + 1
        full_tokens = int(room * self._full_quote_share)
        limit = self._excerpt_tokens
        quoted = most_relevant(
            self._relevance,
            query,
            candidates,
            room,
            also,
            searches,
            by,
            full_tokens=full_tokens,
            rest_cost=self._quote_cost,
            shorter=(lambda p: excerpt(self._relevance, query, p, limit)) if limit else None,
        )
        if limit:
            whole = {id(p) for p in candidates}
            cheap = [p for p in quoted if id(p) not in whole]
        else:
            cheap = quoted[full_cost(quoted, full_tokens) :] if self._quote_cost < 1 else []
        if quoted:
            tokens = {id(p): approx_tokens(p.quote) + 1 for p in quoted}
            reduced = sum(tokens[id(p)] for p in cheap)
            full = sum(tokens.values()) - reduced
            headings = approx_tokens(self._quotes_heading) + 1
            if self._full_quote_share:
                headings += approx_tokens(self._more_heading) + 1
            used += headings + full + math.ceil(reduced * self._quote_cost)
        self._take_notes(ranked, shown, used, budget_tokens)
        return shown, quoted, cheap

    def _ranked(self, query: str, searches: Sequence[str]) -> list[MemoryItem]:
        """The notes of the store and the archive, most relevant first; further ``searches``
        take turns with the query."""
        pool = [*self.items, *self.archived]
        texts = [item.text for item in pool]
        by = self._search_relevance
        if by is None or not searches:
            rows = scores_many(self._relevance, [query, *searches], texts)
        else:
            rows = [self._relevance.scores(query, texts), *scores_many(by, searches, texts)]
        orders = [sorted(range(len(pool)), key=lambda i, row=row: -row[i]) for row in rows]
        return [pool[i] for i in _in_turns(orders)]

    def _take_notes(
        self, ranked: Sequence[MemoryItem], shown: list[MemoryItem], used: int, limit: int
    ) -> int:
        """Add to ``shown`` the best-ranked notes not yet in it, while what recall shows stays
        within ``limit`` tokens; ``used`` is what it holds so far. Returns the new total."""
        for item in ranked[len(shown) :]:
            cost = approx_tokens(self._line(item)) + 1
            if used + cost > limit:
                break
            shown.append(item)
            used += cost
        return used

    def _found(
        self,
        shown: Sequence[MemoryItem],
        quoted: Sequence[Passage],
        cheap: Sequence[Passage],
        at: datetime,
    ) -> str:
        """What a recall shows: the notes, then the quotes in the order they were said. When
        only some quotes are charged at the lower cost, those come last under their own
        heading, so whoever sends them in the cheaper form can tell them apart."""
        lines = self._notes_shown(shown, at)
        if not quoted:
            return lines
        later = {id(p) for p in cheap} if self._full_quote_share else set()
        said = sorted(quoted, key=lambda p: (p.start, p.index))
        found = [lines, self._quotes_heading, *(p.quote for p in said if id(p) not in later)]
        if later:
            found += [self._more_heading, *(p.quote for p in said if id(p) in later)]
        return "\n".join(found)

    def _notes_shown(self, shown: Sequence[MemoryItem], at: datetime) -> str:
        """The notes part of what a recall shows."""
        notes = list(shown)
        if self._dated:
            notes.sort(key=lambda item: self._span(item) or (at, at))
        return "\n".join(self._line(item) for item in notes)

    def _ask_what_is_missing(self, query: str, found: str) -> list[str]:
        """Further searches the model asks for after seeing what the first one found."""
        completion = self._llm.complete(
            model=self._extract_model,
            system=SEARCH_SYSTEM,
            prompt="\n\n".join(
                [
                    "## Question\n" + query,
                    "## Found by searching with the question\n" + (found or "(nothing)"),
                    "## Task\n"
                    "Say what the answer still needs that was not found. Write up to "
                    f"{self._search_again} more searches, one per line: each a few words that "
                    "the missing note or passage would itself contain, about one thing only. "
                    "A question about several things, or about how two events relate, needs "
                    "each of them found. Reply NONE if nothing is missing.",
                ]
            ),
            max_tokens=512,
            effort=self._extract_effort,
            tag="recall_search",
        )
        if not _finished(completion):
            self.failures["search"] += 1
            return []
        searches = [s for s in _searches(completion.text, self._search_again) if s != query]
        self.stats["recalls_searched_again"] += bool(searches)
        self.stats["further_searches"] += len(searches)
        return searches

    def _show(self, items: Sequence[MemoryItem], at: datetime) -> str:
        if self._running is not None:
            self.stats["reads_during_sleep"] += len(items)
            self.stats["stale_reads"] += sum(i.id in self._running.evicted for i in items)
        return super()._show(items, at)

    # --- sleep --------------------------------------------------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._land(now, force=True)  # a sleep still running finishes before the next starts
        self._extract()
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], self.store_tokens)
        self.stats["sleeps_over_budget"] += self.store_tokens > budget_tokens
        self._running = self._snapshot_plan(now, now + self._sleep_duration, budget_tokens)
        self._changed = False
        self._edited.clear()
        self._land(now)

    def _snapshot_plan(self, now: datetime, commit_at: datetime, budget: int) -> _RunningSleep:
        snapshot = [item.model_copy(deep=True) for item in self.items]
        kept, evicted = self._plan(snapshot, now, budget)
        return _RunningSleep(
            commit_at=commit_at,
            budget=budget,
            seen={item.id: item.stamp for item in snapshot},
            kept=kept,
            evicted={item.id for item in evicted},
            archived=frozenset(item.id for item in self.archived),
        )

    def _replan(self, now: datetime) -> None:
        """Under ``invalidate``: if wake changed the store since sleep's plan, plan again."""
        running = self._running
        if running is None or self._commit_protocol != "invalidate":
            return
        if {item.id: item.stamp for item in self.items} == running.seen:
            return
        self.stats["replans"] += 1
        # Scores already made are written back first, so the new plan does not ask for them again.
        scored = {item.id: item.importance for item in running.kept}
        for item in self.items:
            if item.importance is None and item.stamp == running.seen.get(item.id):
                item.importance = scored.get(item.id)
        self._running = self._snapshot_plan(now, running.commit_at, running.budget)

    def _plan(
        self, items: list[MemoryItem], now: datetime, budget_tokens: int
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        """What sleep decides for ``items``: ``(kept, evicted)``. Scores importance in place."""
        if self.policy != "scored":
            key = KEYS[self.policy]
            if self.protect is not None:
                protect = self.protect
                return evict(items, budget_tokens, lambda i: (protect(i), key(i)))
            return evict(items, budget_tokens, key)
        if self.config.w_llm > 0 and items:
            score_importance(self._llm, items)
            if any(item.importance is None for item in items):
                self.failures["importance"] += 1  # retried at the next sleep
        return forget(items, budget_tokens, now, self.config)

    def _land(self, now: datetime, *, force: bool = False) -> None:
        """Commit the running sleep if it has finished by ``now``."""
        if self._running is None or (now < self._running.commit_at and not force):
            return
        self._replan(now)
        running = self._running
        self._running = None
        live = {item.id: item for item in self.items}
        changed = {
            i for i, item in live.items() if i in running.seen and item.stamp != running.seen[i]
        }
        if self._commit_protocol == "overwrite":
            written = {i for i in changed if live[i].version != running.seen[i][0]}
            self.stats["lost_writes"] += (
                sum(i not in running.seen for i in live)  # added meanwhile
                + len(written)
                + sum(i not in live for i in running.seen if i not in running.evicted)  # undeleted
            )
            self.stats["lost_recalls"] += sum(live[i].recalls - running.seen[i][1] for i in changed)
            self.stats["evicted_in_use"] += len(changed & running.evicted)
            self.stats["items_cut"] += len(running.evicted & live.keys())
            # A note promoted while sleep ran is not in sleep's plan. It goes back to the
            # archive: overwriting the store must not drop a note from both levels.
            self._demote(
                [live[i] for i in sorted(running.evicted & live.keys())]
                + [item for item in self.items if item.id in running.archived]
            )
            self.items = running.kept
        else:
            self.stats["aborted_evictions"] += len(changed & running.evicted)
            for item in running.kept:
                current = live.get(item.id)
                if current is not None and current.importance is None and item.id not in changed:
                    current.importance = item.importance
            gone = (running.evicted & live.keys()) - changed
            self.stats["items_cut"] += len(gone)
            self._demote([item for item in self.items if item.id in gone])
            self.items = [item for item in self.items if item.id not in gone]
        self.stats["commits_over_budget"] += self.store_tokens > running.budget
