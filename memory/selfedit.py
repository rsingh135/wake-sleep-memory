"""Condition B: self-editing memory (MemGPT / Mem0 style), no importance scores.

* **Wake** (``observe``): events are buffered; every ``batch_size`` events one LLM call reads
  the current memory, the last few already-processed events as context, and the new batch,
  and returns ADD / UPDATE / DELETE operations (an empty list is the no-op). Memory lags the
  activity by up to one batch: events still in the buffer are not yet remembered.
* **Sleep** (``consolidate``): buffered events are processed first, then ``SLEEP_MODEL``
  rewrites the whole store (merge, generalize, fix contradictions) to fit the budget; items
  changed since the last sleep are marked so newer evidence wins. Each rewritten memory names
  the items it came from, so their evidence carries over (a memory kept word for word stays
  the same item). If the rewrite is still too long, or unusable, later items are dropped until
  the store fits. Sleep is skipped when nothing changed and the store already fits.
* **Recall**: memories ranked by relevance to the current app, window and summaries (the same
  scorer C uses), as short ``- habit`` lines within the budget. Every item shown has the recall
  counted on it (``recalls``, ``last_recalled``); B itself never reads those counts.
* Unusable or cut-off LLM replies are counted in ``failures``.
* Memories are the shared :class:`memory.items.MemoryItem`, stamped with event times, so C can
  add importance scoring and forgetting on top of this store.

Memories are task-to-help habits, not timing statistics or raw events: the pilots showed raw
history mostly raises false alarms, and timing habits barely predict fresh decisions (#6).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from harness.llm import DECISION_MODEL, LLM, SLEEP_MODEL, Completion
from memory.base import DecisionContext, Observation
from memory.items import MemoryItem, store_tokens
from memory.relevance import LexicalRelevance, Relevance

# Wake extraction runs every batch (hundreds of calls per run), so it uses the cheap model;
# the sleep rewrite runs once per day per user.
EXTRACT_MODEL = DECISION_MODEL

_PURPOSE = (
    "You keep a short memory of one person's computer habits, for an assistant that must "
    "decide when this person is about to want help from an AI chatbot and what help. "
    "Memories are task-to-help habits: what kind of work leads them to ask an AI and what "
    "they ask for (e.g. '在WPS写报告时，常请AI润色或翻译'), and what work they do without "
    "asking (e.g. 'edits spreadsheets in Excel without AI help'). Never record timing "
    "statistics (times of day, how often, how long ago) or one-off details such as a single "
    "file, page or question. Each memory is one short sentence written in the same language "
    "as the activity it comes from (Chinese activity gives a Chinese memory), keeping app "
    "names and key task words exactly as they appear: memories are matched to new activity "
    "by shared words, so never translate them. Answer with the requested JSON only."
)

# Same store, different thing written down. The 2026-11-28 runs showed activity-level habits
# reach decisions of both labels unchanged: they say which activity is assistant-prone, not
# which moment in it. This purpose asks for what happens just before a request instead.
TRIGGER_PURPOSE = (
    "You keep a short memory of one person's computer habits, for an assistant that must "
    "decide, minute by minute, whether this person is about to turn to an AI chatbot and for "
    "what. Most of the time they keep working without asking, even in work where they "
    "sometimes ask. So each memory records a trigger: what they were looking at or had just "
    "done in the few minutes right before they asked, and what they asked for (e.g. "
    "'在WPS写报告时，刚粘贴一段英文原文后，常请AI翻译'). Where it is visible, also record what "
    "the same work looks like when they carry on without asking (e.g. 'scrolls and "
    "highlights a PDF for long stretches without asking'). Do not write memories that only "
    "say an application or kind of work often involves AI: say what sets the moments they "
    "ask apart from the rest of that work. Never record timing statistics (times of day, "
    "how often, how long ago) or one-off details such as a single file, page or question. "
    "Each memory is one short sentence written in the same language as the activity it "
    "comes from (Chinese activity gives a Chinese memory), keeping app names and key task "
    "words exactly as they appear: memories are matched to new activity by shared words, so "
    "never translate them. Answer with the requested JSON only."
)

# Conversations instead of screen activity (LongMemEval): the memory holds dated facts to answer
# questions from, not habits that predict a request.
CHAT_PURPOSE = (
    "You keep a memory of what one user and an assistant have said to each other across "
    "many conversations, so that the assistant can later answer the user's questions about "
    "them. Each memory is one short, self-contained sentence recording something worth "
    "recalling: a fact about the user (events, plans, purchases, people, places, "
    "preferences, amounts, counts), or something specific the assistant told or recommended "
    "to the user. Begin each memory with the date of the conversation it comes from, as "
    "[YYYY-MM-DD], and keep names, numbers and dates exactly as they were said. When a later "
    "conversation changes a fact, UPDATE its memory to the new value and the new date, and "
    "keep the earlier value in a few words ('previously ...'). Do not record small talk. "
    "Write in the language of the conversation. Answer with the requested JSON only."
)

# The same, with events the user places relative to the conversation ("three weeks ago")
# worked out to a date while the conversation's own date is at hand: at question time the
# answering model has to do that arithmetic from the note alone, and often gets it wrong.
CHAT_RESOLVE_PURPOSE = CHAT_PURPOSE.replace(
    " Do not record small talk.",
    " When the user places an event relative to the conversation ('yesterday', 'last "
    "Saturday', 'three weeks ago', 'for two months now'), keep their words and add the date "
    "it works out to from the conversation's date, as '(about YYYY-MM-DD)'. Do not record "
    "small talk.",
)
assert CHAT_RESOLVE_PURPOSE != CHAT_PURPOSE

PURPOSES = {
    "habit": _PURPOSE,
    "trigger": TRIGGER_PURPOSE,
    "chat": CHAT_PURPOSE,
    "chat-resolve": CHAT_RESOLVE_PURPOSE,
}
# What one stored memory is called in the extraction task. The habit wording is kept byte for
# byte: the response cache is keyed on the prompt.
_UNIT = {"chat": "memory", "chat-resolve": "memory"}

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["ADD", "UPDATE", "DELETE"]},
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["op", "id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["operations"],
    "additionalProperties": False,
}

SLEEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "from": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "from"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["memories"],
    "additionalProperties": False,
}


def _finished(completion: Completion) -> bool:
    """False for cut-off or refused replies (the fakes in tests leave stop_reason unset)."""
    return completion.stop_reason in (None, "end_turn")


_RETRY = (
    "\n\nYour previous reply could not be used: it did not give the operations themselves. "
    'Reply with one JSON object of this form: {"operations": [{"op": "ADD", "id": "", '
    '"text": "..."}]}. The value of "operations" is a list, empty when there is nothing to '
    "record. Do not repeat the schema."
)
_OPERATIONS_KEY = re.compile(r'"operations"\s*:\s*(?=\[)')


def _operations(text: str) -> list[Any] | None:
    """The operations of an extraction reply, or None when it holds none.

    Besides the requested ``{"operations": [...]}``, three shapes small models produce are
    read, each seen in hundreds of replies: the list wrapped in a copy of the schema whose
    braces do not balance, the operations on their own without the wrapper, and a single
    operation. A reply that only repeats the schema has no list and stays unusable.
    """
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        reply = None
    if isinstance(reply, dict):
        if isinstance(reply.get("operations"), list):
            return reply["operations"]
        if "op" in reply:
            return [reply]
    if isinstance(reply, list):
        return reply
    decoder = json.JSONDecoder()
    if found := _OPERATIONS_KEY.search(text):
        try:
            return decoder.raw_decode(text, found.end())[0]
        except json.JSONDecodeError:
            return None
    try:  # bare operations, their surrounding brackets cut off with the prose around them
        bare = json.loads(f"[{text}]")
    except json.JSONDecodeError:
        return None
    return bare if all(isinstance(op, dict) and "op" in op for op in bare) else None


def _lines(events: Sequence[Observation]) -> str:
    return "\n".join(f"- {e.render()}" for e in events) or "(none)"


class SelfEditMemory:
    name = "selfedit"

    def __init__(
        self,
        llm: LLM,
        batch_size: int = 50,
        context_events: int = 5,
        relevance: Relevance | None = None,
        purpose: str = "habit",
        name: str | None = None,
        model: str | None = None,
        effort: str | None = None,
    ) -> None:
        self._llm = llm
        if name:
            self.name = name
        self._purpose = PURPOSES[purpose]
        self._unit = _UNIT.get(purpose, "habit")
        self._extract_model = model or EXTRACT_MODEL
        # One reasoning effort for both memory calls, for runs that fix the effort of every
        # call the model under test makes. Left out, note-writing is cheap and the rewrite
        # thinks harder.
        self._extract_effort = effort or "low"
        self._sleep_effort = effort or "medium"
        self._relevance = relevance or LexicalRelevance()
        self._batch_size = batch_size
        self._context_events = context_events
        self._buffer: list[Observation] = []
        self._context: list[Observation] = []
        self.items: list[MemoryItem] = []
        self._next_id = 1
        self._changed = False  # any operation applied since the last sleep
        self._batch_id: str | None = None  # the batch being read
        # Provenance, for saying afterwards where a piece of information was lost: when the
        # observations of each batch started, which batches a note was ever written from, and
        # what the last recall showed.
        self.batches: dict[str, tuple[datetime, ...]] = {}
        self.noted: set[str] = set()
        self.last_shown: list[MemoryItem] = []
        self._edited: set[str] = set()  # ids added or changed since the last sleep
        # Unusable or cut-off LLM replies, by step, so pilots can report them.
        self.failures: Counter[str] = Counter()
        # How often the budget actually bound: sleeps, rewrites that came back over budget, and
        # items then cut to fit. If these stay at zero, forgetting was never exercised.
        self.stats: Counter[str] = Counter()

    @property
    def store_tokens(self) -> int:
        return store_tokens(self.items)

    # --- wake ---------------------------------------------------------------------------

    def observe(self, event: Observation) -> None:
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size:
            self._extract()

    def _extract(self) -> None:
        if not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        self._batch_id = f"b{len(self.batches) + 1}"
        self.batches[self._batch_id] = tuple(e.start for e in batch)
        try:
            self._read(batch)
        finally:
            self._batch_id = None

    def _read(self, batch: list[Observation]) -> None:
        """Update the notes from one batch of observations."""
        prompt = "\n\n".join(
            [
                "## Current memory\n" + self._numbered(),
                "## Earlier activity (already processed; context only)\n" + _lines(self._context),
                "## New activity (oldest first)\n" + _lines(batch),
                "## Task\n"
                f"Update the memory from the new activity. ADD a new {self._unit} (empty id); "
                "UPDATE an "
                "existing memory's text (by id) when new evidence refines or contradicts it; "
                "DELETE a memory (by id, empty text) that is now clearly wrong. Return an empty "
                "list if the new activity teaches nothing new.",
            ]
        )
        at = batch[-1].start
        if not self._ask(prompt, at):
            # Asked once more, saying what was wrong: the wording differs, so a deterministic
            # model (and the response cache) can give another reply.
            self.stats["extract_retries"] += 1
            if not self._ask(prompt + _RETRY, at):
                self.failures["extract"] += 1
        k = self._context_events
        self._context = (self._context + batch)[-k:] if k else []

    def _ask(self, prompt: str, at: datetime) -> bool:
        """Ask for the batch's operations and apply them; False if the reply was unusable."""
        completion = self._llm.complete(
            model=self._extract_model,
            system=self._purpose,
            prompt=prompt,
            schema=EXTRACT_SCHEMA,
            max_tokens=2048,
            effort=self._extract_effort,
            tag="selfedit_extract",
        )
        return _finished(completion) and self._apply(completion.text, at=at)

    def _new_id(self) -> str:
        self._next_id += 1
        return f"m{self._next_id - 1}"

    def _apply(self, text: str, at: datetime) -> bool:
        """Apply the reply's operations as evidence seen at ``at``; False if unusable."""
        operations = _operations(text)
        if operations is None:
            return False
        by_id = {item.id: item for item in self.items}
        for op in operations:
            if not isinstance(op, dict):
                continue
            kind, item_id, body = op.get("op"), op.get("id"), str(op.get("text") or "").strip()
            if kind == "ADD" and body:
                item = MemoryItem(
                    id=self._new_id(),
                    text=body,
                    created=at,
                    last_supported=at,
                    days=[f"{at:%Y-%m-%d}"],
                    sources=[self._batch_id] if self._batch_id else [],
                )
                self.noted.update(item.sources)
                self.items.append(item)
                by_id[item.id] = item
                self._edited.add(item.id)
            elif kind == "UPDATE" and body and item_id in by_id:
                if body != by_id[item_id].text:
                    by_id[item_id].text = body
                    by_id[item_id].importance = None  # judged on the old text: score again
                by_id[item_id].reinforce(at)
                if self._batch_id and self._batch_id not in by_id[item_id].sources:
                    by_id[item_id].sources.append(self._batch_id)
                    self.noted.add(self._batch_id)
                self._edited.add(item_id)
            elif kind == "DELETE" and item_id in by_id:
                self.items.remove(by_id.pop(item_id))
            else:
                continue
            self._changed = True
        return True

    def _numbered(self) -> str:
        return "\n".join(f"[{item.id}] {item.text}" for item in self.items) or "(empty)"

    # --- sleep --------------------------------------------------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._extract()
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], self.store_tokens)
        if not self.items or (not self._changed and self.store_tokens <= budget_tokens):
            return  # nothing to rewrite: skip the call instead of re-billing the same store
        completion = self._llm.complete(
            model=SLEEP_MODEL,
            system=self._purpose,
            prompt=(
                "## Current memory\n"
                + "\n".join(
                    f"- [{m.id}] {'[new] ' if m.id in self._edited else ''}{m.text}"
                    for m in self.items
                )
                + "\n\n## Task\n"
                "Rewrite the memory: merge duplicates, generalize repeated observations into "
                "habits, and drop timing statistics and one-off details. Items marked [new] "
                "were added or changed since the last rewrite; where they contradict older "
                "items, trust the new ones. For each memory, list in `from` the ids of the "
                "current items it is based on; keep an item's text unchanged if it needs no "
                "edit. Keep each memory in its own language; do not translate. Do not copy "
                "the ids or [new] marks into the text. Put the most useful "
                f"memories first. Use at most {budget_tokens} tokens in total (about four "
                "English characters or one Chinese character per token); shorter is better."
            ),
            schema=SLEEP_SCHEMA,
            max_tokens=2 * budget_tokens + 2048,  # room for JSON and CJK-heavy text
            effort=self._sleep_effort,
            tag="selfedit_sleep",
        )
        rewritten = self._parse_sleep(completion.text) if _finished(completion) else None
        if rewritten:
            by_id = {item.id: item for item in self.items}
            items: list[MemoryItem] = []
            for text, src in rewritten:
                item = self._carry(text, [by_id[i] for i in src if i in by_id], now)
                if any(item is kept for kept in items):  # reused twice: second gets its own id
                    item = item.model_copy(update={"id": self._new_id()}, deep=True)
                items.append(item)
            self.items = items
        else:
            # An empty rewrite of a non-empty store is treated as a failure, not as "forget all".
            self.failures["sleep"] += 1
        self._changed = False
        self._edited.clear()
        before = len(self.items)
        self.stats["sleeps_over_budget"] += self.store_tokens > budget_tokens
        self._fit(budget_tokens)
        self.stats["items_cut"] += before - len(self.items)

    def _carry(self, text: str, sources: list[MemoryItem], now: datetime) -> MemoryItem:
        """The rewritten memory, with the evidence of the items it came from."""
        if len(sources) == 1 and sources[0].text == text:
            return sources[0]  # unchanged: same item, evidence and importance score
        if not sources:
            return MemoryItem(
                id=self._new_id(),
                text=text,
                created=now,
                last_supported=now,
                days=[f"{now:%Y-%m-%d}"],
            )
        return MemoryItem(
            id=self._new_id(),
            text=text,
            created=min(s.created for s in sources),
            last_supported=max(s.last_supported for s in sources),
            support=sum(s.support for s in sources),
            days=sorted({d for s in sources for d in s.days}),
            recalls=sum(s.recalls for s in sources),
            last_recalled=max((s.last_recalled for s in sources if s.last_recalled), default=None),
            sources=list(dict.fromkeys(b for s in sources for b in s.sources)),
        )

    @staticmethod
    def _parse_sleep(text: str) -> list[tuple[str, list[str]]] | None:
        try:
            memories = json.loads(text).get("memories")
        except (json.JSONDecodeError, AttributeError):
            return None
        if not isinstance(memories, list):
            return None
        out = []
        for m in memories:
            if not isinstance(m, dict) or not isinstance(m.get("text"), str):
                continue
            src = m.get("from")
            ids = [i for i in src if isinstance(i, str)] if isinstance(src, list) else []
            if m["text"].strip():
                out.append((m["text"].strip(), ids))
        return out

    def _fit(self, budget_tokens: int) -> None:
        kept, used = [], 0
        for item in self.items:
            used += item.tokens
            if used > budget_tokens:
                break
            kept.append(item)
        self.items = kept

    # --- recall -------------------------------------------------------------------------

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        if not self.items:
            self.last_shown = []
            return ""
        query = ctx.query_text
        scores = self._relevance.scores(query, [item.text for item in self.items])
        order = sorted(range(len(self.items)), key=lambda i: -scores[i])
        shown: list[MemoryItem] = []
        used = 0
        for item in (self.items[i] for i in order):
            if used + item.tokens > budget_tokens:
                break
            shown.append(item)
            used += item.tokens
        return self._show(shown, ctx.time)

    def _show(self, items: Sequence[MemoryItem], at: datetime) -> str:
        """Render the recalled items and count the recall on each: a recall is a cache hit."""
        for item in items:
            item.recalled(at)
        self.last_shown = list(items)
        return "\n".join(item.line for item in items)
