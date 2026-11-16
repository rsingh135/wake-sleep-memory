"""Condition B: self-editing memory (MemGPT / Mem0 style), no importance scores.

* **Wake** (``observe``): events are buffered; every ``batch_size`` events one LLM call reads
  the current memory, the last few already-processed events as context, and the new batch,
  and returns ADD / UPDATE / DELETE operations (an empty list is the no-op). Memory lags the
  activity by up to one batch: events still in the buffer are not yet remembered.
* **Sleep** (``consolidate``): buffered events are processed first, then ``SLEEP_MODEL``
  rewrites the whole store (merge, generalize, fix contradictions) to fit the budget; items
  changed since the last sleep are marked so newer evidence wins. If the rewrite is still
  too long, or unusable, later items are dropped until the store fits. Sleep is skipped when
  nothing changed and the store already fits.
* **Recall**: memories ranked by IDF-weighted word overlap with the current app, window and
  summaries, as short ``- habit`` lines within the budget.
* Unusable or cut-off LLM replies are counted in ``failures``.

Memories are task-to-help habits, not timing statistics or raw events: the pilots showed raw
history mostly raises false alarms, and timing habits barely predict fresh decisions (#6).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from harness.llm import DECISION_MODEL, LLM, SLEEP_MODEL, Completion
from memory.base import DecisionContext, approx_tokens, truncate_lines
from pab.loader import Event

# Wake extraction runs every batch (hundreds of calls per run), so it uses the cheap model;
# the sleep rewrite runs once per day per user.
EXTRACT_MODEL = DECISION_MODEL

_PURPOSE = (
    "You keep a short memory of one person's computer habits, for an assistant that must "
    "decide when this person is about to want help from an AI chatbot and what help. "
    "Memories are task-to-help habits: what kind of work leads them to ask an AI and what "
    "they ask for (e.g. 'when drafting a report in WPS, asks AI to polish or translate it'), "
    "and what work they do without asking (e.g. 'edits spreadsheets in Excel without AI "
    "help'). Never record timing statistics (times of day, how often, how long ago) or "
    "one-off details such as a single file, page or question. Each memory is one short "
    "sentence; keep app names and key terms exactly as they appear in the activity. "
    "Answer with the requested JSON only."
)

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["ADD", "UPDATE", "DELETE"]},
                    "id": {"type": "integer"},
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
    "properties": {"memories": {"type": "array", "items": {"type": "string"}}},
    "required": ["memories"],
    "additionalProperties": False,
}


class MemoryItem(BaseModel):
    id: int
    text: str
    new: bool = True  # added or changed since the last sleep


def _cost(text: str) -> int:
    return approx_tokens(text) + 1


_LATIN = re.compile(r"[a-z][a-z0-9]+")
_CJK_RUN = re.compile(r"[㐀-鿿]+")


def _terms(text: str) -> set[str]:
    """Latin words plus CJK character bigrams (Chinese has no spaces between words)."""
    terms = set(_LATIN.findall(text.lower()))
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def _finished(completion: Completion) -> bool:
    """False for cut-off or refused replies (the fakes in tests leave stop_reason unset)."""
    return completion.stop_reason in (None, "end_turn")


def _lines(events: Sequence[Event]) -> str:
    return "\n".join(f"- {e.render()}" for e in events) or "(none)"


class SelfEditMemory:
    name = "selfedit"

    def __init__(self, llm: LLM, batch_size: int = 50, context_events: int = 5) -> None:
        self._llm = llm
        self._batch_size = batch_size
        self._context_events = context_events
        self._buffer: list[Event] = []
        self._context: list[Event] = []
        self.items: list[MemoryItem] = []
        self._next_id = 1
        self._changed = False  # any operation applied since the last sleep
        # Unusable or cut-off LLM replies, by step, so pilots can report them.
        self.failures: Counter[str] = Counter()

    @property
    def store_tokens(self) -> int:
        return sum(_cost(item.text) for item in self.items)

    # --- wake ---------------------------------------------------------------------------

    def observe(self, event: Event) -> None:
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size:
            self._extract()

    def _extract(self) -> None:
        if not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        prompt = "\n\n".join(
            [
                "## Current memory\n" + self._numbered(),
                "## Earlier activity (already processed; context only)\n" + _lines(self._context),
                "## New activity (oldest first)\n" + _lines(batch),
                "## Task\n"
                "Update the memory from the new activity. ADD a new habit (id 0); UPDATE an "
                "existing memory's text (by id) when new evidence refines or contradicts it; "
                "DELETE a memory (by id, empty text) that is now clearly wrong. Return an empty "
                "list if the new activity teaches nothing new.",
            ]
        )
        completion = self._llm.complete(
            model=EXTRACT_MODEL,
            system=_PURPOSE,
            prompt=prompt,
            schema=EXTRACT_SCHEMA,
            max_tokens=2048,
            effort="low",
            tag="selfedit_extract",
        )
        if not (_finished(completion) and self._apply(completion.text)):
            self.failures["extract"] += 1
        k = self._context_events
        self._context = (self._context + batch)[-k:] if k else []

    def _apply(self, text: str) -> bool:
        """Apply the reply's operations; False if the reply is unusable."""
        try:
            operations = json.loads(text).get("operations")
        except (json.JSONDecodeError, AttributeError):
            return False
        if not isinstance(operations, list):
            return False
        by_id = {item.id: item for item in self.items}
        for op in operations:
            if not isinstance(op, dict):
                continue
            kind, item_id, body = op.get("op"), op.get("id"), str(op.get("text") or "").strip()
            if kind == "ADD" and body:
                self.items.append(MemoryItem(id=self._next_id, text=body))
                by_id[self._next_id] = self.items[-1]
                self._next_id += 1
            elif kind == "UPDATE" and body and item_id in by_id:
                by_id[item_id].text = body
                by_id[item_id].new = True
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
        if not self.items or (not self._changed and self.store_tokens <= budget_tokens):
            return  # nothing to rewrite: skip the call instead of re-billing the same store
        completion = self._llm.complete(
            model=SLEEP_MODEL,
            system=_PURPOSE,
            prompt=(
                "## Current memory\n"
                + "\n".join(f"- {'[new] ' if m.new else ''}{m.text}" for m in self.items)
                + "\n\n## Task\n"
                "Rewrite the memory: merge duplicates, generalize repeated observations into "
                "habits, and drop timing statistics and one-off details. Items marked [new] "
                "were added or changed since the last rewrite; where they contradict older "
                "items, trust the new ones. Do not copy the [new] marks. Put the most useful "
                f"memories first. Use at most {budget_tokens} tokens in total (about four "
                "English characters or one Chinese character per token); shorter is better."
            ),
            schema=SLEEP_SCHEMA,
            max_tokens=2 * budget_tokens + 2048,  # room for JSON and CJK-heavy text
            effort="medium",
            tag="selfedit_sleep",
        )
        rewritten = self._parse_sleep(completion.text) if _finished(completion) else None
        if rewritten:
            self.items = [
                MemoryItem(id=i, text=t, new=False) for i, t in enumerate(rewritten, start=1)
            ]
            self._next_id = len(self.items) + 1
        else:
            # An empty rewrite of a non-empty store is treated as a failure, not as "forget all".
            self.failures["sleep"] += 1
            for item in self.items:
                item.new = False
        self._changed = False
        self._fit(budget_tokens)

    @staticmethod
    def _parse_sleep(text: str) -> list[str] | None:
        try:
            memories = json.loads(text).get("memories")
        except (json.JSONDecodeError, AttributeError):
            return None
        if not isinstance(memories, list):
            return None
        return [m.strip() for m in memories if isinstance(m, str) and m.strip()]

    def _fit(self, budget_tokens: int) -> None:
        kept, used = [], 0
        for item in self.items:
            used += _cost(item.text)
            if used > budget_tokens:
                break
            kept.append(item)
        self.items = kept

    # --- recall -------------------------------------------------------------------------

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        query: set[str] = set()
        for e in ctx.recent:
            query |= _terms(f"{e.application} {e.window} {e.summary}")
        # Weight shared terms by rarity in the store (IDF): a term every memory has, like
        # "exe" or "ai", ranks nothing.
        item_terms = [_terms(item.text) for item in self.items]
        df = Counter(t for terms in item_terms for t in terms)
        n = len(self.items)
        scores = [sum(math.log(n / df[t]) for t in terms & query) for terms in item_terms]
        order = sorted(range(n), key=lambda i: -scores[i])
        return truncate_lines([f"- {self.items[i].text}" for i in order], budget_tokens)
