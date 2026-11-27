"""Test doubles for the LLM layer and memory modules."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from anthropic.types import TextBlock, ToolUseBlock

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

    def complete(
        self, *, model: str, system: str, prompt: str, schema: Any = None, **_: Any
    ) -> Completion:
        self.prompts.append(prompt)
        self.systems.append(system)
        self.schemas.append(schema)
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


def tool_use(block_id: str, **command: Any) -> ToolUseBlock:
    """A memory-tool call as the SDK returns it."""
    return ToolUseBlock(type="tool_use", id=block_id, name="memory", input=command)


class ScriptedAnthropicClient:
    """``client.messages.create`` serving queued ``(blocks, stop_reason)`` turns to tool-use
    requests; requests without tools (and tool requests once the queue is empty) get a text
    reply that ends the turn. Records a deep copy of every request."""

    def __init__(self, turns: list[tuple[list[Any], str]] | None = None, text: str = "{}"):
        self.turns = list(turns or [])
        self.text = text
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params: Any) -> Any:
        self.requests.append(copy.deepcopy(params))
        if "tools" in params and self.turns:
            content, stop_reason = self.turns.pop(0)
        else:
            content, stop_reason = [TextBlock(type="text", text=self.text)], "end_turn"
        return SimpleNamespace(
            content=content,
            stop_reason=stop_reason,
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=200,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            ),
        )
