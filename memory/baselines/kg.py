"""Knowledge-graph priors baseline (R-kg): count which contexts lead to chatbot use, and to what.

Re-implemented from the ProAgentBench paper's description only; no LLM calls, pure counting.

* **Context keys** of every observed non-chatbot event: its application, keywords of its window
  title (lowercased ASCII words, character bigrams for CJK, file extensions and web boilerplate
  dropped) and a three-hour time-of-day bucket.
* **Outcome**: whether a chatbot event started within ``horizon`` (5 minutes) of the moment.
  An outcome is only counted once a later event reveals it, so ``recall`` never uses anything
  the agent could not have known (the newest moments stay pending).
* **Intent**: the keywords of what was visible at the chatbot event that followed: the typed
  queries and the chat window's title. Never the eval labels, the conversation, the model's
  replies or pipeline-written descriptions. Terms are ranked per key by count x idf over all
  chatbot uses. Terms in over half of all chatbot uses (the assistant's name) are boilerplate
  and dropped, as are terms seen only once after a key that led to several chatbot uses.
* **Recall**: for the keys present in the recent window and the current hour, a header with the
  overall rate and one line per key, ranked by how far its smoothed rate departs from the
  overall rate. Keys seen fewer than ``min_count`` times are not shown; keys of one recent event
  with identical counts (such as the bigrams of one title) nearly always co-occur and are shown
  once. Keys that rarely lead to chatbot use are kept too: they argue against a false alarm.
* **Store budget**: the store is measured as the text it can produce, one rendered line per
  key. Sleep evicts the least-observed keys until that fits. The overall rate, the pending
  moments (at most ``horizon`` old) and the idf table are bookkeeping and are not counted.
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from memory.base import DecisionContext, approx_tokens, truncate_lines
from pab.loader import Event

_ASCII = re.compile(r"[a-z][a-z+#]{2,}")
_CJK = re.compile(r"[一-鿿]+")
_NOISE = frozenset(
    {"exe", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "pdf", "txt", "csv", "json", "zip"}
    | {"html", "htm", "png", "jpg", "jpeg", "ipynb", "www", "com", "cn", "org", "net", "http"}
    | {"https", "the", "and", "for", "with", "this", "that", "you"}
    | {"google", "chrome", "microsoft", "edge", "firefox", "safari", "window", "windows"}
)
HOUR_BUCKET = 3
# Chatbot events further apart than this are separate sessions, as in ``pab.samples``.
SESSION_GAP = timedelta(minutes=2)


def keywords(text: str) -> set[str]:
    """Window-title or query keywords: ASCII words and CJK character bigrams, minus noise."""
    words = set(_ASCII.findall(text.lower())) - _NOISE
    for run in _CJK.findall(text):
        words.update(run[i : i + 2] for i in range(len(run) - 1))
    return words


def _keys(event: Event) -> set[str]:
    keys = {f"kw:{w}" for w in keywords(event.window)}
    if event.application:
        keys.add(f"app:{event.application}")
    return keys | {_hour_key(event.start)}


def _hour_key(t: datetime) -> str:
    lo = t.hour // HOUR_BUCKET * HOUR_BUCKET
    return f"hour:{lo:02d}:00-{lo + HOUR_BUCKET:02d}:00"


def _label(key: str) -> str:
    kind, value = key.split(":", 1)
    return {"app": f"in {value}", "kw": f'window title has "{value}"', "hour": value}[kind]


@dataclass
class _Stats:
    n: int = 0
    followed: int = 0
    intents: Counter[str] = field(default_factory=Counter)


class KGMemory:
    name = "kg"

    def __init__(
        self,
        horizon: timedelta = timedelta(minutes=5),
        min_count: int = 3,
        prior_strength: float = 5.0,
        max_lines: int = 8,
        intent_terms: int = 3,
        kept_intents: int = 10,
    ) -> None:
        self.horizon = horizon
        self.min_count = min_count
        self.prior_strength = prior_strength
        self.max_lines = max_lines
        self.intent_terms = intent_terms
        self.kept_intents = kept_intents
        self._stats: dict[str, _Stats] = {}
        self._pending: deque[tuple[datetime, set[str]]] = deque()
        self._session_keys: set[str] = set()  # keys credited by the ongoing chatbot session
        self._last_llm_end: datetime | None = None  # None: the last event was not a chatbot's
        self._moments = 0
        self._followed = 0
        self._chats = 0
        self._df: Counter[str] = Counter()  # chatbot uses containing each term
        self.stats: Counter[str] = Counter()

    # -- wake -------------------------------------------------------------------------------

    def observe(self, event: Event) -> None:
        while self._pending and self._pending[0][0] + self.horizon < event.start:
            self._count(self._pending.popleft()[1], followed=False)
        if not event.is_llm:
            self._pending.append((event.start, _keys(event)))
            self._last_llm_end = None
            return

        terms = keywords(" ".join([event.window, *event.queries]))
        self._chats += 1
        self._df.update(terms)
        if self._pending:
            self._session_keys = set()
            while self._pending:
                keys = self._pending.popleft()[1]
                self._count(keys, followed=True)
                self._session_keys |= keys
        elif self._last_llm_end is None or event.start - self._last_llm_end > SESSION_GAP:
            self._session_keys = set()  # a chatbot use nothing observed led up to
        for key in self._session_keys:
            if key in self._stats:
                self._stats[key].intents.update(terms)
        self._last_llm_end = event.end

    def _count(self, keys: set[str], followed: bool) -> None:
        self._moments += 1
        self._followed += followed
        for key in keys:
            s = self._stats.setdefault(key, _Stats())
            s.n += 1
            s.followed += followed

    # -- recall -----------------------------------------------------------------------------

    def _base(self) -> float:
        return self._followed / self._moments if self._moments else 0.0

    def _smoothed(self, s: _Stats) -> float:
        return (s.followed + self.prior_strength * self._base()) / (s.n + self.prior_strength)

    def _boilerplate(self, term: str) -> bool:
        return self._df[term] > self._chats / 2

    def _ranked_intents(self, s: _Stats) -> list[str]:
        def score(term: str) -> float:
            return s.intents[term] * math.log(1 + self._chats / self._df.get(term, 1))

        return sorted(s.intents, key=lambda t: (self._boilerplate(t), -score(t), t))

    def _top_intents(self, s: _Stats) -> list[str]:
        terms = [
            t
            for t in self._ranked_intents(s)
            if (s.intents[t] >= 2 or s.followed < 2) and not self._boilerplate(t)
        ]
        return terms[: self.intent_terms]

    def _line(self, key: str) -> str:
        s = self._stats[key]
        line = f"- {_label(key)}: followed by chatbot use {s.followed / s.n:.0%} of {s.n} times"
        if s.followed and (terms := self._top_intents(s)):
            line += "; asked about: " + ", ".join(terms)
        return line

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        present: dict[str, set[int]] = {_hour_key(ctx.time): set()}  # key -> recent events with it
        for i, e in enumerate(ctx.recent):
            for key in _keys(e) - {_hour_key(e.start)}:
                present.setdefault(key, set()).add(i)
        base = self._base()
        candidates = [k for k in present if k in self._stats]
        candidates = [k for k in candidates if self._stats[k].n >= self.min_count]
        candidates.sort(key=lambda k: (-abs(self._smoothed(self._stats[k]) - base), k))

        lines: list[str] = []
        shown: list[tuple[int, int, set[int]]] = []
        for key in candidates:
            s, where = self._stats[key], present[key]
            if any((s.n, s.followed) == (n, f) and where & w for n, f, w in shown):
                continue  # keys of one event with the same counts co-occur: show one
            shown.append((s.n, s.followed, where))
            lines.append(self._line(key))
            if len(lines) == self.max_lines:
                break
        if not lines:
            return ""
        minutes = round(self.horizon.total_seconds() / 60)
        header = (
            f"Chatbot-use priors from this person's history (how often each context was "
            f"followed by chatbot use within {minutes} min; overall {base:.0%} of "
            f"{self._moments} moments):"
        )
        text = truncate_lines([header, *lines], budget_tokens)
        return text if "\n" in text else ""

    # -- sleep ------------------------------------------------------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        for s in self._stats.values():
            if len(s.intents) > self.kept_intents:
                kept = self._ranked_intents(s)[: self.kept_intents]
                s.intents = Counter({t: s.intents[t] for t in kept})
        cost = {k: approx_tokens(self._line(k)) + 1 for k in self._stats}
        total = sum(cost.values())
        self.stats["sleeps"] += 1
        self.stats["peak_store_tokens"] = max(self.stats["peak_store_tokens"], total)
        self.stats["sleeps_over_budget"] += total > budget_tokens
        for key in sorted(self._stats, key=lambda k: (self._stats[k].n, k)):
            if total <= budget_tokens:
                break
            total -= cost.pop(key)
            del self._stats[key]
            self.stats["items_cut"] += 1

    @property
    def store_tokens(self) -> int:
        return sum(approx_tokens(self._line(k)) + 1 for k in self._stats)
