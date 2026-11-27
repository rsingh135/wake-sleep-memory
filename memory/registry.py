"""Name -> memory module factory, so every condition is selected the same way from the CLI."""

from __future__ import annotations

from collections.abc import Callable

from harness.llm import LLM
from memory.base import MemoryModule, NoMemory
from memory.baselines.genagents import GenAgentsMemory
from memory.baselines.recency import RecencyMemory

# Recall cap for the keep-everything ceiling: long histories still fit the decision model.
FULL_RECALL_BUDGET = 150_000

MemoryFactory = Callable[[str, LLM], MemoryModule]

CONDITIONS: dict[str, MemoryFactory] = {
    "none": lambda user_id, llm: NoMemory(),
    "recency": lambda user_id, llm: RecencyMemory(),
    "full": lambda user_id, llm: RecencyMemory("full", fixed_recall_budget=FULL_RECALL_BUDGET),
    "genagents": lambda user_id, llm: GenAgentsMemory(llm),
}
