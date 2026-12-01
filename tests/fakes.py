"""Test doubles for the LLM layer and memory modules."""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from harness.llm import Completion, Usage
from memory.base import DecisionContext
from pab.loader import Event


class FakeLLM:
    """Answers every decision with a fixed JSON reply and records prompts."""

    def __init__(self, reply: dict[str, Any] | str | None = None) -> None:
        default = {
            "need_help": True,
            "intent": "Coding & Programming",
            "predicted_query": "q",
            "confidence": 0.7,
        }
        reply = default if reply is None else reply
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.schemas: list[dict[str, Any] | None] = []
        self.efforts: list[str | None] = []
        self.models: list[str] = []

    def complete(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: Any = None,
        effort: str | None = None,
        **_: Any,
    ) -> Completion:
        self.prompts.append(prompt)
        self.systems.append(system)
        self.schemas.append(schema)
        self.efforts.append(effort)
        self.models.append(model)
        return Completion(text=self.reply, model=model, usage=Usage(input_tokens=10))


class SpyMemory:
    """Records the order of observe / recall / consolidate calls."""

    name = "spy"

    def __init__(self) -> None:
        self.calls: list[tuple[str, datetime]] = []

    def observe(self, event: Event) -> None:
        self.calls.append(("observe", event.start))

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        self.calls.append(("recall", ctx.time))
        return "remembered"

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self.calls.append(("sleep", now))


class FakeAnthropicClient:
    """Mimics ``client.messages.create`` closely enough for :class:`AnthropicLLM`."""

    def __init__(self, text: str = '{"ok": true}', stop_reason: str = "end_turn") -> None:
        self.calls = 0
        self.text = text
        self.stop_reason = stop_reason
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=20,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )
