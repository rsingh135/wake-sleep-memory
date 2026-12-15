"""Memory kept as pages: sleep files each new note under the subjects it is about, and recall
shows whole pages instead of single notes.

The store, the archive and the raw record are :class:`memory.cache.CacheMemory`'s, and wake
writes the same notes. What is added is a level above the notes. At each sleep one model call
files the notes written since the last one onto pages, one page per subject (a person, a
project, a hobby, a place, something the user does again and again), reusing a page when the
subject has one. A page is a list of note ids and holds no text of its own, so there is no
second copy of a fact to go stale: a note the wake later corrects reads corrected on its
page, a deleted note drops off it, and a note demoted to the archive stays on it.

Recall ranks notes as before and takes them in that order, but a note that is on a page
brings its page with it, shown whole, oldest note first, when it fits. That is the point: a
question about how often, when last or what now needs every note on a subject, and ranking
notes one by one against the question finds the ones worded like it and misses the rest. A
page too long for the room left is shown in part and says so. With ``navigate`` the model is
first shown the question and the index of pages and names the pages to open; those come
first.

Filing is done without reasoning (effort ``minimal``) whatever the notes are written at: it
is sorting, one call per conversation, and at ``medium`` it cost more than writing the notes.

Quotes from the raw record are untouched: pages replace how notes are chosen and laid out,
within the same share of the recall budget.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from harness.llm import LLM
from memory.base import DecisionContext, approx_tokens
from memory.cache import CacheMemory
from memory.items import MemoryItem
from memory.selfedit import _finished

FILE_SYSTEM = (
    "You organise a user's memory into pages. The memory is a list of short dated notes about "
    "what the user and an assistant said to each other. A page gathers every note about one "
    "subject: a person, a pet, a project, a job, a hobby, a place, a trip, a possession, a "
    "health matter, or something the user does again and again. A good page is one you could "
    "open to answer 'how many times', 'when did this last happen' or 'what is it now' about "
    "its subject. Name a page with a short, specific noun phrase ('Yoga classes', 'Sister "
    "Emma', 'Trip to Japan'), never with a broad category ('Health', 'Hobbies', 'Misc'). "
    "Answer with the requested JSON only."
)
FILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "filed": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "pages": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "pages"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["filed"],
    "additionalProperties": False,
}
NAVIGATE_SYSTEM = (
    "You are looking something up in a user's memory, which is organised into pages by "
    "subject. You are shown a question and the index of pages. Name the pages worth opening "
    "to answer it, most useful first. Answer with the requested JSON only."
)
NAVIGATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"open": {"type": "array", "items": {"type": "string"}}},
    "required": ["open"],
    "additionalProperties": False,
}
PAGES_PER_NOTE = 2
FILING_EFFORT = "minimal"
OTHER_NOTES = "Other notes"
MORE_ON_PAGE = "({n} more notes on this page are not shown)"


def _json(text: str, key: str) -> list[Any] | None:
    """The list under ``key`` in a JSON reply, or the reply itself when it is the bare list."""
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            reply = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    if isinstance(reply, dict):
        reply = reply.get(key)
    return reply if isinstance(reply, list) else None


def _same(title: str) -> str:
    """What two spellings of one page title share."""
    return " ".join(title.lower().split())


class PagesMemory(CacheMemory):
    def __init__(self, llm: LLM, *, navigate: int = 0, **cache_kwargs: Any) -> None:
        if not cache_kwargs.get("archive"):
            raise ValueError("pages need the archive: a page keeps the notes the store evicts")
        super().__init__(llm, **cache_kwargs)
        # ``navigate``: the model names up to this many pages to open, from the index, before
        # the notes are laid out. One more model call per recall.
        self._navigate = navigate
        self.pages: dict[str, list[str]] = {}  # title -> note ids, in the order filed
        self._titles: dict[str, str] = {}  # normalised title -> title
        self._filed: set[str] = set()  # ids of notes that have been through filing
        self._opened: list[str] = []  # titles the model asked for in the recall under way
        self._layout: dict[str, list[MemoryItem]] = {}  # what the search under way shows

    # --- sleep: file the notes written since the last one ---------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._land(now, force=True)
        self._extract()
        new = [item for item in self.items if item.id not in self._filed]
        if new:
            self._file(new)
        super().consolidate(now, budget_tokens)

    def _index(self) -> str:
        live = {item.id for item in (*self.items, *self.archived)}
        rows = [
            f"- {title} ({sum(i in live for i in ids)} notes)" for title, ids in self.pages.items()
        ]
        return "\n".join(rows) or "(no pages yet)"

    def _file(self, new: Sequence[MemoryItem]) -> None:
        prompt = "\n\n".join(
            [
                "## Pages so far\n" + self._index(),
                "## New notes\n" + "\n".join(f"[{item.id}] {item.text}" for item in new),
                "## Task\n"
                "File each new note. Give the id and the page or pages it belongs on: one "
                f"page as a rule, at most {PAGES_PER_NOTE} when it is about two subjects at "
                "once. Use a page from the list, spelled exactly, whenever the note is about "
                "that subject; start a new page only for a subject the list does not have. A "
                "note about nothing a page could gather (a one-off remark) gets an empty list.",
            ]
        )
        completion = self._llm.complete(
            model=self._extract_model,
            system=FILE_SYSTEM,
            prompt=prompt,
            schema=FILE_SCHEMA,
            max_tokens=1024,
            effort=FILING_EFFORT,
            tag="pages_file",
        )
        filed = _json(completion.text, "filed") if _finished(completion) else None
        if filed is None:
            # Left unfiled, to be offered again at the next sleep with whatever is new then.
            self.failures["file"] += 1
            return
        known = {item.id for item in new}
        for row in filed:
            if not isinstance(row, dict) or row.get("id") not in known:
                continue
            titles = row.get("pages")
            for title in (titles if isinstance(titles, list) else [])[:PAGES_PER_NOTE]:
                title = " ".join(str(title).split())
                if not title:
                    continue
                title = self._titles.setdefault(_same(title), title)
                ids = self.pages.setdefault(title, [])
                if row["id"] not in ids:
                    ids.append(row["id"])
        self._filed.update(known)
        self.stats["notes_filed"] += len(known)
        self.stats["page_filings"] += 1

    # --- recall: notes shown by page ------------------------------------------------------

    def _recall_with_archive(self, ctx: DecisionContext, budget_tokens: int) -> str:
        self._opened = self._ask_which_pages(ctx.query_text) if self._navigate else []
        return super()._recall_with_archive(ctx, budget_tokens)

    def _ask_which_pages(self, query: str) -> list[str]:
        if not self.pages:
            return []
        completion = self._llm.complete(
            model=self._extract_model,
            system=NAVIGATE_SYSTEM,
            prompt="\n\n".join(
                [
                    "## Question\n" + query,
                    "## Index of pages\n" + self._index(),
                    f"## Task\nName up to {self._navigate} pages to open, spelled exactly as "
                    "in the index. An empty list if none of them bears on the question.",
                ]
            ),
            schema=NAVIGATE_SCHEMA,
            max_tokens=256,
            effort=self._extract_effort,
            tag="pages_navigate",
        )
        named = _json(completion.text, "open") if _finished(completion) else None
        if named is None:
            self.failures["navigate"] += 1
            return []
        titles = [self._titles.get(_same(str(name))) for name in named]
        opened = list(dict.fromkeys(t for t in titles if t))[: self._navigate]
        self.stats["pages_opened"] += len(opened)
        return opened

    def _search(self, query: str, searches: Sequence[str], budget_tokens: int):
        self._layout = {}
        return super()._search(query, searches, budget_tokens)

    def _take_notes(
        self, ranked: Sequence[MemoryItem], shown: list[MemoryItem], used: int, limit: int
    ) -> int:
        """Notes in rank order, as before, but a note that is on a page brings the page: the
        whole of it if it fits, else its best-ranked notes and a line saying how many are
        left out. Pages the model opened come before any of this."""
        position = {item.id: k for k, item in enumerate(ranked)}
        by_id = {item.id: item for item in ranked}
        have = {item.id for item in shown}

        def on(title: str) -> list[MemoryItem]:
            return [by_id[i] for i in self.pages[title] if i in by_id]

        def cost_of(title: str, items: Sequence[MemoryItem]) -> int:
            """What adding ``items`` under ``title`` costs. A page opened with notes still
            missing also pays for the line that says so."""
            cost = sum(approx_tokens(self._line(item)) + 1 for item in items)
            if title in self._layout:
                return cost
            cost += approx_tokens(f"### {title}") + 1
            left = [i for i in on(title) if i.id not in have] if title in self.pages else []
            if len(left) > len(items):
                cost += approx_tokens(MORE_ON_PAGE.format(n=len(left))) + 1
            return cost

        def add(title: str, items: Sequence[MemoryItem]) -> None:
            nonlocal used
            used += cost_of(title, items)
            self._layout.setdefault(title, []).extend(items)
            shown.extend(items)
            have.update(item.id for item in items)

        def open_page(title: str) -> bool:
            """Show the page whole, or as many of its best-ranked notes as fit. False when
            not even one fits."""
            notes = [item for item in on(title) if item.id not in have]
            if used + cost_of(title, notes) <= limit:
                add(title, notes)
                return True
            fit: list[MemoryItem] = []
            for item in sorted(notes, key=lambda item: position[item.id]):
                if used + cost_of(title, [*fit, item]) > limit:
                    break
                fit.append(item)
            if fit:
                add(title, fit)
            return bool(fit)

        # A page of one note is that note: it is shown with the single notes, untitled.
        home: dict[str, str] = {}
        for title in self.pages:
            if len(on(title)) > 1:
                for item in on(title):
                    home.setdefault(item.id, title)
        for title in self._opened:
            if title in home.values() and title not in self._layout and not open_page(title):
                return used
        for item in ranked:
            if item.id in have:
                continue
            title = home.get(item.id)
            if title is not None and title not in self._layout:
                if not open_page(title):
                    break
            elif used + cost_of(title or OTHER_NOTES, [item]) <= limit:
                add(title or OTHER_NOTES, [item])
            else:
                break
        return used

    def _notes_shown(self, shown: Sequence[MemoryItem], at: datetime) -> str:
        def when(item: MemoryItem) -> tuple[Any, str]:
            return (self._span(item) or (item.created, item.created), item.id)

        live = {item.id for item in (*self.items, *self.archived)} - {i.id for i in shown}
        blocks = []
        for title in self._layout:  # in the order recall reached them: best-ranked first
            notes = sorted(self._layout[title], key=when)
            lines = [f"### {title}", *(self._line(item) for item in notes)]
            left = sum(i in live for i in self.pages.get(title, ()))
            if left > 0:
                lines.append(MORE_ON_PAGE.format(n=left))
            blocks.append("\n".join(lines))
        return "\n".join(blocks)
