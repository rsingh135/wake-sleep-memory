"""Condition C: B's self-editing store, with importance ranking for recall and forgetting.

Wake extraction and the sleep rewrite are B's (:class:`memory.selfedit.SelfEditMemory`),
unchanged. C adds, at sleep, an LLM importance score for every new or rewritten item
(:func:`memory.importance.score_importance`), and then:

* **Forgetting**: when the store is over budget, evict the lowest value-per-token items
  (:func:`memory.importance.forget`) instead of B's "drop the tail of the rewrite".
* **Recall**: rank by ``relevance x importance x recency`` and fill the budget in that order
  (:func:`memory.importance.rank_for_recall`) instead of B's relevance-only order.

Each part can be switched off for the ablations, and the signal weights come from
:class:`memory.importance.ImportanceConfig`.

C also keeps the outcome of each recall: when the items it put in a decision prompt are
followed, within ``hit_horizon``, by the person starting a chatbot session, each gets a hit.
This uses only what the agent sees afterwards on screen, never a label. The counts feed
ranking only when ``config.w_usage`` is above zero (the ``importance-usage`` condition).
Recalls happen only at decision points, so in an offline run the amount of feedback follows
how densely decisions are sampled, and warm-up days (no decisions) give none.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from harness.llm import LLM
from memory.base import DecisionContext, truncate_lines
from memory.importance import ImportanceConfig, forget, rank_for_recall, score_importance
from memory.relevance import Relevance
from memory.selfedit import SelfEditMemory
from pab.loader import Event


class RankedMemory(SelfEditMemory):
    def __init__(
        self,
        llm: LLM,
        *,
        name: str = "importance",
        config: ImportanceConfig | None = None,
        rank_recall: bool = True,
        rank_forget: bool = True,
        relevance: Relevance | None = None,
        hit_horizon: timedelta = timedelta(minutes=5),
        **selfedit_kwargs,
    ) -> None:
        super().__init__(llm, relevance=relevance, **selfedit_kwargs)
        self.name = name
        self.config = config or ImportanceConfig()
        self._rank_recall = rank_recall
        self._rank_forget = rank_forget
        self._now: datetime | None = None
        self._hit_horizon = hit_horizon
        # Recalls whose outcome is not known yet: (decision time, ids of the items shown).
        self._pending: list[tuple[datetime, list[str]]] = []

    def observe(self, event: Event) -> None:
        self._settle(event)
        super().observe(event)

    def _settle(self, event: Event) -> None:
        """Credit recalls that this event shows were followed by a chatbot session."""
        open_recalls = []
        by_id = {item.id: item for item in self.items}
        for at, ids in self._pending:
            if event.start > at + self._hit_horizon:
                continue  # nothing followed in time: a recall with no hit
            if event.is_llm and event.start >= at:
                for item_id in ids:
                    if item := by_id.get(item_id):  # gone if a sleep rewrote it since
                        item.hits += 1
                        item.last_hit = event.start
                continue
            open_recalls.append((at, ids))
        self._pending = open_recalls

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._now = now
        super().consolidate(now, budget_tokens)

    def _fit(self, budget_tokens: int) -> None:
        # Called at the end of every sleep that rewrote (or failed to rewrite) the store.
        if self.config.w_llm > 0 and self.items:
            score_importance(self._llm, self.items)
            # Items the reply left out fall back to behavioral evidence alone; count the sleep
            # so a run reports it (they are retried at the next sleep).
            if any(item.importance is None for item in self.items):
                self.failures["importance"] += 1
        if not self._rank_forget or self._now is None:
            super()._fit(budget_tokens)
            return
        self.items, _ = forget(self.items, budget_tokens, self._now, self.config)

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        if not self._rank_recall or not self.items:
            return super().recall(ctx, budget_tokens)
        query = "\n".join(f"{e.application} {e.window} {e.summary}" for e in ctx.recent)
        chosen = rank_for_recall(
            self.items, query, self._relevance, ctx.time, budget_tokens, self.config
        )
        for item in chosen:
            item.recalls += 1
        if chosen:
            self._pending.append((ctx.time, [item.id for item in chosen]))
        return truncate_lines([item.line for item in chosen], budget_tokens)
