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

The sleep rewrite is told the budget, so in C (as in B) the LLM does most of the forgetting and
the policy only handles what is left over. :mod:`memory.cache` is the store where the eviction
policy is the only thing that forgets.
"""

from __future__ import annotations

from datetime import datetime

from harness.llm import LLM
from memory.base import DecisionContext
from memory.importance import ImportanceConfig, forget, rank_for_recall, score_importance
from memory.relevance import Relevance
from memory.selfedit import SelfEditMemory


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
        **selfedit_kwargs,
    ) -> None:
        super().__init__(llm, relevance=relevance, **selfedit_kwargs)
        self.name = name
        self.config = config or ImportanceConfig()
        self._rank_recall = rank_recall
        self._rank_forget = rank_forget
        self._now: datetime | None = None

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
        return self._show(chosen, ctx.time)
