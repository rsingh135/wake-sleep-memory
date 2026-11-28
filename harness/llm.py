"""Thin LLM layer: one ``complete`` call, an on-disk response cache, and a cost log.

Every condition goes through this, so model, effort and output format are held constant and
reruns are free: a request identical to an earlier one is served from the cache. The cache key
covers the full request, so changing a prompt or model invalidates exactly what it should.
"""

from __future__ import annotations

import hashlib
import json
import os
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

    def get(self, key: str) -> Completion | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return Completion.model_validate_json(row[0]) if row else None

    def put(self, key: str, completion: Completion) -> None:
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

    def record(self, completion: Completion, tag: str) -> None:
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


class MissingCredentialsError(RuntimeError):
    pass


# A key for the harness alone. Tools that read ANTHROPIC_API_KEY from the shell (Claude Code
# among them) do not see it, so experiment runs can be billed to an API key while everything
# else on the machine keeps its own login.
HARNESS_KEY = "HARNESS_ANTHROPIC_API_KEY"


def harness_api_key(env_file: Path = Path(".env")) -> str | None:
    """``HARNESS_ANTHROPIC_API_KEY`` from the environment, else from a local ``.env`` file."""
    if key := os.environ.get(HARNESS_KEY):
        return key
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() == HARNESS_KEY:
            return value.strip().strip("'\"") or None
    return None


def check_credentials() -> None:
    """Fail before any work starts, instead of deep inside a worker thread."""
    if harness_api_key():
        return
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return
    if (Path.home() / ".config" / "anthropic").exists():
        return  # an `ant auth login` profile the SDK will pick up
    raise MissingCredentialsError(
        f"No Anthropic credentials: put {HARNESS_KEY}=... in .env (gitignored), or export "
        "ANTHROPIC_API_KEY, or run `ant auth login`."
    )


def default_llm(run_dir: Path = Path("runs")) -> AnthropicLLM:
    check_credentials()
    client = None
    if key := harness_api_key():
        import anthropic

        client = anthropic.Anthropic(api_key=key, max_retries=6)
    return AnthropicLLM(
        ResponseCache(run_dir / "llm_cache.sqlite"), CostLog(run_dir / "cost.jsonl"), client
    )
