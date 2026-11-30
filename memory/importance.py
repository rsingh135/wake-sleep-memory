"""Condition C's contribution: rank memories by importance, for recall and for forgetting.

Each item gets three signals in [0, 1]:

* **LLM importance**: a sleep-time judgment on a fixed rubric of how much the memory helps
  predict when this person will want AI help and what kind (:func:`score_importance`).
* **Behavioral evidence**: how often the habit was observed, counting distinct days more than
  repeats within a day (a habit seen on five days beats one seen five times in an hour).
* **Recency**: exponential decay since the item last gained evidence.

Importance is a weighted mix of the first two. An optional fourth signal, **recall frequency**
(``w_recall``, off by default), is how often the item was retrieved into a decision: a plain
count, saturating at ``recall_scale``, so a memory the agent keeps using gains importance and
one it never uses does not. With it on, a recall also counts as an access for recency, as in a
least-recently-used cache. Recall ranks items by
``relevance x importance x recency`` and fills the token budget in that order. Forgetting
evicts the lowest *value per token* (importance x recency, divided by length) until the store
fits its budget, so one long, low-value note goes before several short, useful ones.

Every factor is floored, so a zero in one signal lowers an item's rank without erasing it.
Setting a weight to 0 gives the ablations (LLM-only importance, no behavioral signal).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from harness.llm import LLM, SLEEP_MODEL
from memory.items import MemoryItem, store_tokens
from memory.relevance import Relevance


class ImportanceConfig(BaseModel):
    w_llm: float = 0.6
    w_behavior: float = 0.4
    w_recall: float = 0.0  # weight of the recall-frequency signal; 0 leaves it out
    recall_scale: float = 5.0  # recall signal reaches ~0.63 at this many recalls
    recency_half_life_days: float = 7.0
    evidence_scale: float = 3.0  # behavioral signal reaches ~0.63 at this much evidence
    floor: float = 0.1


def _floored(x: float, floor: float) -> float:
    return floor + (1 - floor) * min(1.0, max(0.0, x))


def recency(item: MemoryItem, now: datetime, cfg: ImportanceConfig) -> float:
    last = item.last_access if cfg.w_recall > 0 else item.last_supported
    age_days = max(0.0, (now - last).total_seconds() / 86400)
    return 0.5 ** (age_days / cfg.recency_half_life_days)


def behavior(item: MemoryItem, cfg: ImportanceConfig) -> float:
    days = max(1, len(item.days))
    evidence = days + 0.25 * max(0, item.support - days)
    return 1 - math.exp(-evidence / cfg.evidence_scale)


def recall_frequency(item: MemoryItem, cfg: ImportanceConfig) -> float:
    """How often the item was retrieved into a decision, saturating towards 1."""
    return 1 - math.exp(-item.recalls / cfg.recall_scale)


def importance(item: MemoryItem, cfg: ImportanceConfig) -> float:
    """Weighted mix of the importance signals; the LLM's is left out until it has scored."""
    parts = [(cfg.w_behavior, behavior(item, cfg))]
    if item.importance is not None:
        parts.append((cfg.w_llm, item.importance))
    if cfg.w_recall > 0:
        parts.append((cfg.w_recall, recall_frequency(item, cfg)))
    total = sum(w for w, _ in parts)
    if total == 0:
        return 0.0
    return sum(w * v for w, v in parts) / total


def value(item: MemoryItem, now: datetime, cfg: ImportanceConfig) -> float:
    """What keeping the item is worth, before dividing by its length."""
    return _floored(importance(item, cfg), cfg.floor) * _floored(recency(item, now, cfg), cfg.floor)


def forget(
    items: Sequence[MemoryItem], budget_tokens: int, now: datetime, cfg: ImportanceConfig
) -> tuple[list[MemoryItem], list[MemoryItem]]:
    """Evict lowest value-per-token items until the rest fit. Returns ``(kept, evicted)``.

    Greedy eviction can overshoot: a big item evicted late may free enough room for small
    items evicted earlier. Those are restored, most valuable first, while they still fit.
    """
    kept = list(items)
    evicted: list[MemoryItem] = []
    used = store_tokens(kept)
    order = sorted(kept, key=lambda i: (value(i, now, cfg) / i.tokens, i.last_supported, i.id))
    for item in order:
        if used <= budget_tokens:
            break
        kept.remove(item)
        evicted.append(item)
        used -= item.tokens
    for item in sorted(evicted, key=lambda i: (-value(i, now, cfg), i.id)):
        if used + item.tokens <= budget_tokens:
            evicted.remove(item)
            kept.append(item)
            used += item.tokens
    order_in = {i.id: n for n, i in enumerate(items)}
    kept.sort(key=lambda i: order_in[i.id])
    return kept, evicted


def rank_for_recall(
    items: Sequence[MemoryItem],
    query: str,
    relevance: Relevance,
    now: datetime,
    budget_tokens: int,
    cfg: ImportanceConfig,
) -> list[MemoryItem]:
    """Items in priority order that fit the budget (a long item is skipped, not truncated)."""
    rel = relevance.scores(query, [i.text for i in items])
    scored = sorted(
        zip(items, rel, strict=True),
        key=lambda p: (
            -_floored(p[1], cfg.floor) * value(p[0], now, cfg),
            p[0].id,
        ),
    )
    chosen: list[MemoryItem] = []
    used = 0
    for item, _ in scored:
        if used + item.tokens <= budget_tokens:
            chosen.append(item)
            used += item.tokens
    return chosen


# --- LLM importance judgment (run at sleep) ---------------------------------------------------

IMPORTANCE_SYSTEM = (
    "You maintain notes about one person's computer habits for an assistant that must decide, "
    "at any moment, whether the person is about to want help from an AI chatbot and with what. "
    "Rate how useful each note is for that decision in the coming days, from 1 to 10.\n"
    "10: a specific, repeated pattern linking a kind of work to a kind of AI help "
    "(e.g. 'when reading English papers in the PDF reader, asks AI to translate passages').\n"
    "7: a clear recurring task or preference that often comes before asking AI for help.\n"
    "4: general background (tools they use, their field) with a weak link to asking for help.\n"
    "1: a one-off detail unlikely to matter again.\n"
    "Judge usefulness only, not how interesting the note is. Rate every note by its id."
)

IMPORTANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "score": {"type": "integer"}},
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["scores"],
    "additionalProperties": False,
}


def parse_importance(text: str, ids: set[str]) -> dict[str, float]:
    """Scores mapped to [0, 1]; unknown ids and malformed entries are ignored."""
    try:
        rows = json.loads(text).get("scores", [])
    except (json.JSONDecodeError, AttributeError):
        return {}
    out: dict[str, float] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        i, s = row.get("id"), row.get("score")
        if i in ids and isinstance(s, int | float) and not isinstance(s, bool):
            out[i] = (min(10.0, max(1.0, float(s))) - 1) / 9
    return out


def score_importance(
    llm: LLM,
    items: Sequence[MemoryItem],
    *,
    model: str = SLEEP_MODEL,
    batch_size: int = 40,
    only_unscored: bool = True,
) -> int:
    """Set ``item.importance`` from the LLM rubric. Returns how many items were scored."""
    todo = [i for i in items if not (only_unscored and i.importance is not None)]
    scored = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        prompt = "Notes:\n" + "\n".join(f"[{i.id}] {i.text}" for i in batch)
        completion = llm.complete(
            model=model,
            system=IMPORTANCE_SYSTEM,
            prompt=prompt,
            schema=IMPORTANCE_SCHEMA,
            max_tokens=4096,
            effort="low",
            tag="importance",
        )
        scores = parse_importance(completion.text, {i.id for i in batch})
        for item in batch:
            if item.id in scores:
                item.importance = scores[item.id]
                scored += 1
    return scored
