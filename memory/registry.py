"""Name -> memory module factory, so every condition is selected the same way from the CLI."""

from __future__ import annotations

from collections.abc import Callable

from harness.llm import LLM
from memory.base import MemoryModule, NoMemory

MemoryFactory = Callable[[str, LLM], MemoryModule]

CONDITIONS: dict[str, MemoryFactory] = {
    "none": lambda user_id, llm: NoMemory(),
}
