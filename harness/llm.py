"""Thin LLM layer: one ``complete`` call, an on-disk response cache, and a cost log.

Every condition goes through this, so model, effort and output format are held constant and
reruns are free: a request identical to an earlier one is served from the cache. The cache key
covers the full request, so changing a prompt or model invalidates exactly what it should.

``converse`` is the multi-turn variant for tool-use loops (Condition A's memory tool): one call
per assistant turn, keyed on the whole conversation so far, so a replayed loop is served turn
by turn from the cache as long as the tool results come out the same.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

DECISION_MODEL = "claude-haiku-5-5"
SLEEP_MODEL = "claude-sonnet-5-5"

# USD per million tokens (input, output), first-party API, as listed 2026-10. Estimates only;
# the Anthropic console is the source of truth for spend.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def cost_usd(self, model: str) -> float:
        inp, out = PRICES.get(model, (0.0, 0.0))
        # Cache reads bill at roughly a tenth of input; writes at about 1.25x.
        billed_in = (
            self.input_tokens
            + 0.1 * self.cache_read_input_tokens
            + 1.25 * self.cache_creation_input_tokens
        )
        return (billed_in * inp + self.output_tokens * out) / 1e6


class Completion(BaseModel):
    text: str
    model: str
    usage: Usage
    stop_reason: str | None = None
    from_cache: bool = False


class Turn(BaseModel):
    """One assistant turn of a tool-use conversation, its blocks as plain API dicts."""

    content: list[dict[str, Any]]
    model: str
    usage: Usage
    stop_reason: str | None = None
    from_cache: bool = False


class LLM(Protocol):
    def complete(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        effort: str | None = None,
        tag: str = "",
    ) -> Completion: ...


def request_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache:
    """SQLite map from request hash to completion JSON. Safe to share across threads."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self._lock = threading.Lock()

    def get[M: BaseModel](self, key: str, kind: type[M] = Completion) -> M | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return kind.model_validate_json(row[0]) if row else None

    def put(self, key: str, completion: Completion | Turn) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, completion.model_dump_json())
            )
            self._db.commit()


class CostLog:
    """Append-only JSONL of every billed (non-cached) call."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()

    def record(self, completion: Completion | Turn, tag: str) -> None:
        row = {
            "at": datetime.now(UTC).isoformat(),
            "tag": tag,
            "model": completion.model,
            **completion.usage.model_dump(),
            "usd": round(completion.usage.cost_usd(completion.model), 6),
        }
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def total_usd(self) -> float:
        if not self.path.exists():
            return 0.0
        with self.path.open(encoding="utf-8") as f:
            return sum(json.loads(line)["usd"] for line in f if line.strip())


class AnthropicLLM:
    """Claude via the official SDK, with caching and cost logging."""

    def __init__(self, cache: ResponseCache, cost_log: CostLog, client: Any | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=6)
        self._client = client
        self._cache = cache
        self._cost = cost_log

    def complete(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        effort: str | None = None,
        tag: str = "",
    ) -> Completion:
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        output_config: dict[str, Any] = {}
        if effort:
            output_config["effort"] = effort
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if output_config:
            params["output_config"] = output_config

        key = request_key(params)
        if hit := self._cache.get(key):
            return hit.model_copy(update={"from_cache": True})

        response = self._client.messages.create(**params)
        text = "".join(b.text for b in response.content if b.type == "text")
        u = response.usage
        completion = Completion(
            text=text,
            model=model,
            stop_reason=response.stop_reason,
            usage=Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_read_input_tokens=u.cache_read_input_tokens or 0,
                cache_creation_input_tokens=u.cache_creation_input_tokens or 0,
            ),
        )
        self._cost.record(completion, tag)
        # Refusals and truncations are not cached, so a rerun can recover them.
        if response.stop_reason == "end_turn":
            self._cache.put(key, completion)
        return completion

    def converse(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
        effort: str | None = None,
        tag: str = "",
    ) -> Turn:
        """One turn of a client-side tool loop: the caller runs the tools in ``content``.

        Blocks come back as plain dicts (thinking blocks included) so the caller can pass them
        back unchanged as the next assistant message.
        """
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
        }
        if effort:
            params["output_config"] = {"effort": effort}

        # Wrapped so a turn can never be mistaken for a ``complete`` entry with the same body.
        key = request_key({"turn": params})
        if hit := self._cache.get(key, Turn):
            return hit.model_copy(update={"from_cache": True})

        response = self._client.messages.create(**params)
        u = response.usage
        turn = Turn(
            content=[b.to_dict(mode="json", exclude_none=True) for b in response.content],
            model=model,
            stop_reason=response.stop_reason,
            usage=Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_read_input_tokens=u.cache_read_input_tokens or 0,
                cache_creation_input_tokens=u.cache_creation_input_tokens or 0,
            ),
        )
        self._cost.record(turn, tag)
        # A tool-use turn is as reproducible as a final one given the same history.
        if response.stop_reason in ("end_turn", "tool_use"):
            self._cache.put(key, turn)
        return turn


class MissingCredentialsError(RuntimeError):
    pass


def check_credentials() -> None:
    """Fail before any work starts, instead of deep inside a worker thread."""
    import os

    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return
    if (Path.home() / ".config" / "anthropic").exists():
        return  # an `ant auth login` profile the SDK will pick up
    raise MissingCredentialsError(
        "No Anthropic credentials: export ANTHROPIC_API_KEY=... (or run `ant auth login`)."
    )


def default_llm(run_dir: Path = Path("runs")) -> AnthropicLLM:
    check_credentials()
    return AnthropicLLM(
        ResponseCache(run_dir / "llm_cache.sqlite"), CostLog(run_dir / "cost.jsonl")
    )
