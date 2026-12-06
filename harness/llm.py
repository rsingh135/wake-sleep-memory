"""Thin LLM layer: one ``complete`` call, an on-disk response cache, and a cost log.

Every condition goes through this, so model, effort and output format are held constant and
reruns are free: a request identical to an earlier one is served from the cache. The cache key
covers the full request, so changing a prompt or model invalidates exactly what it should.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from pydantic import BaseModel

DECISION_MODEL = "claude-haiku-5-5"
SLEEP_MODEL = "claude-sonnet-5-5"

# USD per million tokens (input, output), first-party API, as listed 2026-10. Estimates only;
# the Anthropic console is the source of truth for spend.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    # Sail Research, docs.sailresearch.com/pricing as of 2026-11-30. One price per model, so
    # each is the tier its runs here used: Default (ASAP) for Kimi and DeepSeek, and Flex for
    # Qwen, which Sail serves on no other tier. A run on a cheaper tier is overestimated.
    # GLM-5.3 is left out because its runs used two tiers (Balanced 0.50 / 2.50, Flex
    # 0.40 / 1.80); its cost is worked out by hand in docs/results.md.
    "moonshotai/Kimi-K3.1-Pro": (1.50, 10.00),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.09, 0.30),
    "Qwen/Qwen3.6-35B-A3B": (0.05, 0.40),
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
        images: Sequence[bytes] = (),
        after_images: str = "",
        captions: Sequence[str] = (),
    ) -> Completion:
        """``images`` (PNG) follow ``prompt`` in the user's turn, and ``after_images`` follows
        them. ``captions``, one per image, are text put right before each image. Only models
        that read images take them."""
        ...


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
        images: Sequence[bytes] = (),
        after_images: str = "",
        captions: Sequence[str] = (),
    ) -> Completion:
        if images or after_images or captions:
            raise NotImplementedError("images are only sent to OpenAI-compatible endpoints")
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


class BackgroundResponseError(RuntimeError):
    """A background response failed, was cancelled, or did not finish in time."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}
_INCOMPLETE_REASONS = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}
_PENDING = ("queued", "in_progress")

# Service tiers an endpoint serves only as background responses that the caller polls (Sail
# Research's flex tier); every other tier is a synchronous chat completion.
BACKGROUND_TIERS = frozenset({"flex"})
# A reasoning model's thinking is billed against the same output cap as its answer, so a cap
# sized for the answer can be used up before the answer starts. Callers keep passing the room
# the visible answer needs; this much is added on top for the thinking, by effort. ``minimal``
# adds nothing, which keeps requests made before this table existed unchanged. The sizes are
# generous guesses, not measured: a reply that still comes back cut off means raise them.
REASONING_ROOM = {"low": 8192, "medium": 24576, "high": 49152, "max": 65536}
POLL_SECONDS = 10.0
# Sail's flex tier may queue a first request for up to an hour and then generates 10 to 20
# tokens a second, so an answer that reasons for tens of thousands of tokens can take hours.
BACKGROUND_DEADLINE_SECONDS = 6 * 3600.0
# A poll that still fails after the SDK's own retries is tried again, waiting twice as long
# each time up to the cap, this many times in a row before the response is given up: an
# outage of about ten minutes should not throw away an hour in the flex queue.
POLL_FAILURES_TOLERATED = 5
POLL_BACKOFF_MAX_SECONDS = 300.0
# HTTP statuses a later poll may not get again (with 5xx): the ones the OpenAI SDK retries.
_RETRYABLE_STATUSES = frozenset({408, 409, 429})


def extract_json(text: str) -> str:
    """The outermost ``{...}`` of a reply, for models that wrap JSON in prose or a code fence.

    Returned as is when no braces are found, so the caller's own parsing reports the failure.
    """
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def unwrap_schema_echo(text: str, schema: dict[str, Any]) -> str:
    """The answer of a reply that copied the schema's shape around it.

    Shown a schema in the prompt, small models sometimes reply
    ``{"type": "object", "properties": {<the answer>}, "required": [...]}``. The object under
    ``properties`` is returned when it has the schema's required keys and the reply itself
    has none of them; any other reply comes back unchanged. A reply that only repeats the
    schema still fails the caller's own parsing, as it should.
    """
    required = schema.get("required") or list(schema.get("properties", {}))
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return text
    if not required or not isinstance(reply, dict) or any(key in reply for key in required):
        return text
    inner = reply.get("properties")
    if isinstance(inner, dict) and all(key in inner for key in required):
        return json.dumps(inner, ensure_ascii=False)
    return text


class _Turn(NamedTuple):
    """One request's words and images, apart from the form either API wants them in."""

    system: str
    prompt: str
    images: tuple[bytes, ...]
    after_images: str
    captions: tuple[str, ...] = ()

    def parts(self, text: str, image: Callable[[bytes], dict[str, Any]]) -> list[dict[str, Any]]:
        """The user's turn as content parts: the prompt, each image under its caption if it
        has one, and what follows the images. ``text`` is the API's name for a text part."""
        said = [{"type": text, "text": self.prompt}]
        for k, png in enumerate(self.images):
            if self.captions:
                said.append({"type": text, "text": self.captions[k]})
            said.append(image(png))
        return [*said, {"type": text, "text": self.after_images}]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


class OpenAICompatLLM:
    """Any model behind an OpenAI-compatible chat endpoint (open models, hosted or local).

    Structured output is asked for in the prompt and cut out of the reply, because support
    for a schema parameter differs between servers. ``effort`` is sent as the reasoning
    effort, for servers that serve reasoning models. Reasoning printed inside ``<think>``
    tags is removed from the reply; reasoning returned in its own field is never read.

    ``service_tier`` picks the endpoint's queue. A tier in :data:`BACKGROUND_TIERS` is
    served only as a background response, so the request is submitted and then polled.
    """

    def __init__(
        self,
        cache: ResponseCache,
        cost_log: CostLog,
        client: Any,
        base_url: str = "",
        service_tier: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._cache = cache
        self._cost = cost_log
        self._base_url = base_url
        self._service_tier = service_tier
        self._sleep = sleep
        self._clock = clock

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
        images: Sequence[bytes] = (),
        after_images: str = "",
        captions: Sequence[str] = (),
    ) -> Completion:
        if images and schema:
            raise ValueError("a schema is asked for at the end of the prompt: not with images")
        if after_images and not images:
            raise ValueError("after_images without images: put the text in the prompt")
        if captions and len(captions) != len(images):
            raise ValueError(f"{len(captions)} captions for {len(images)} images: one each")
        if schema:
            prompt += (
                "\n\nReply with one JSON object and nothing else, matching this JSON schema:\n"
                + json.dumps(schema, ensure_ascii=False)
            )
        # Without images the user's turn is the prompt alone, as it always was, so requests
        # cached before images existed are still found. With them the key holds each image's
        # hash in place of its bytes.
        turn = _Turn(system, prompt, tuple(images), after_images, tuple(captions))
        user: Any = prompt
        if images:
            user = turn.parts("text", lambda i: {"type": "image", "sha256": _sha256(i)})
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if effort:
            params["reasoning_effort"] = effort
        # The same model name on another server is another model: key on the endpoint too.
        # The service tier is left out: it changes the queue, not the model or the request.
        key = request_key({"provider": "openai-compat", "base_url": self._base_url, **params})
        if hit := self._cache.get(key):
            # Unwrapped on the way out as well: replies cached before the unwrapping existed.
            text = unwrap_schema_echo(hit.text, schema) if schema else hit.text
            return hit.model_copy(update={"from_cache": True, "text": text})

        # After the cache key: the room changes only whether a reply is cut off, and cut-off
        # replies are never cached.
        sent = {**params, "max_tokens": max_tokens + REASONING_ROOM.get(effort or "", 0)}
        if self._service_tier in BACKGROUND_TIERS:
            raw, stop_reason, usage = self._background(sent, turn)
        else:
            raw, stop_reason, usage = self._chat(sent, turn)
        text = _THINK.sub("", raw).strip()
        completion = Completion(
            text=unwrap_schema_echo(extract_json(text), schema) if schema else text,
            model=model,
            stop_reason=stop_reason,
            usage=usage,
        )
        self._cost.record(completion, tag)
        if completion.stop_reason == "end_turn":
            self._cache.put(key, completion)
        return completion

    def _chat(self, params: dict[str, Any], turn: _Turn) -> tuple[str, str | None, Usage]:
        tier = {"service_tier": self._service_tier} if self._service_tier else {}
        if turn.images:
            content = turn.parts(
                "text", lambda i: {"type": "image_url", "image_url": {"url": _data_url(i)}}
            )
            messages = [params["messages"][0], {"role": "user", "content": content}]
            params = {**params, "messages": messages}
        response = self._client.chat.completions.create(**params, **tier)
        choice = response.choices[0]
        u = response.usage
        return (
            choice.message.content or "",
            _STOP_REASONS.get(choice.finish_reason, choice.finish_reason),
            Usage(
                input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                output_tokens=getattr(u, "completion_tokens", 0) or 0,
            ),
        )

    def _background(self, params: dict[str, Any], turn: _Turn) -> tuple[str, str | None, Usage]:
        """The same request through the Responses API in background mode, polled to the end."""
        user: Any = turn.prompt
        if turn.images:
            content = turn.parts(
                "input_text", lambda i: {"type": "input_image", "image_url": _data_url(i)}
            )
            user = [{"role": "user", "content": content}]
        request: dict[str, Any] = {
            "model": params["model"],
            "instructions": turn.system,
            "input": user,
            "max_output_tokens": params["max_tokens"],
            "temperature": params["temperature"],
        }
        if "reasoning_effort" in params:
            request["reasoning"] = {"effort": params["reasoning_effort"]}
        response = self._client.responses.create(
            **request, background=True, service_tier=self._service_tier
        )
        response = self._poll(response)
        if response.status == "completed":
            stop_reason: str | None = "end_turn"
        elif response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details else None
            # Never None: a reply that stopped early must not be read as finished.
            stop_reason = _INCOMPLETE_REASONS.get(reason, reason) if reason else "incomplete"
        else:
            error = response.error
            detail = f"{error.code}: {error.message}" if error else "no error given"
            raise BackgroundResponseError(f"response {response.id} {response.status}: {detail}")
        u = response.usage
        return (
            response.output_text or "",
            stop_reason,
            Usage(
                input_tokens=getattr(u, "input_tokens", 0) or 0,
                output_tokens=getattr(u, "output_tokens", 0) or 0,
            ),
        )

    def _poll(self, response: Any) -> Any:
        """Wait for a background response to leave the queue.

        A poll that fails in a way a later poll may not (see :func:`_poll_may_recover`) is
        repeated with backoff, up to :data:`POLL_FAILURES_TOLERATED` times in a row. If
        waiting fails for good or runs past the deadline, the response is cancelled so it
        does not go on running (and billing)."""
        # Kept apart: a malformed poll reply must not stop the response being cancelled.
        response_id = response.id
        start = self._clock()
        failures = 0  # in a row
        try:
            while response.status in _PENDING:
                waited = self._clock() - start
                if waited >= BACKGROUND_DEADLINE_SECONDS:
                    raise BackgroundResponseError(
                        f"response {response_id} still {response.status} after {waited:.0f}s"
                    )
                self._sleep(min(POLL_SECONDS * 2**failures, POLL_BACKOFF_MAX_SECONDS))
                try:
                    response = self._client.responses.retrieve(response_id)
                except Exception as error:
                    if not _poll_may_recover(error):
                        raise
                    if failures == POLL_FAILURES_TOLERATED:
                        raise BackgroundResponseError(
                            f"response {response_id}: {failures + 1} failed polls in a row"
                        ) from error
                    failures += 1
                else:
                    failures = 0
        except BaseException:
            with contextlib.suppress(Exception):
                self._client.responses.cancel(response_id)
            raise
        return response


def _poll_may_recover(error: Exception) -> bool:
    """Whether a failed poll is worth repeating: a dropped connection, a timeout, rate
    limiting or a server error. A bad key or an unknown response id stays wrong."""
    import openai

    if isinstance(error, openai.APIConnectionError):  # timeouts included
        return True
    return isinstance(error, openai.APIStatusError) and (
        error.status_code in _RETRYABLE_STATUSES or error.status_code >= 500
    )


# Credentials for the harness alone. Tools that read ANTHROPIC_API_KEY or OPENAI_API_KEY from
# the shell (Claude Code among them) do not see these, so experiment runs can be billed to
# their own keys while everything else on the machine keeps its own login.
HARNESS_KEY = "HARNESS_ANTHROPIC_API_KEY"
OPENAI_COMPAT_KEY = "HARNESS_OPENAI_API_KEY"
OPENAI_COMPAT_URL = "HARNESS_OPENAI_BASE_URL"
OPENAI_COMPAT_TIER = "HARNESS_OPENAI_SERVICE_TIER"  # optional


def env_value(name: str, env_file: Path = Path(".env")) -> str | None:
    """``name`` from the environment, else from a local ``.env`` file."""
    if value := os.environ.get(name):
        return value
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        found, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and found.strip() == name:
            return value.strip().strip("'\"") or None
    return None


def harness_api_key(env_file: Path = Path(".env")) -> str | None:
    """``HARNESS_ANTHROPIC_API_KEY`` from the environment, else from a local ``.env`` file."""
    return env_value(HARNESS_KEY, env_file)


def check_credentials() -> None:
    """Fail with instructions when no Anthropic credentials can be found."""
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


def is_claude(model: str) -> bool:
    return model.startswith("claude")


class RoutingLLM:
    """Sends Claude models to the Anthropic API and every other model to the OpenAI-compatible
    endpoint. Each client is built on first use, so a run needs only the credentials of the
    models it calls."""

    def __init__(self, run_dir: Path = Path("runs")) -> None:
        self._cache = ResponseCache(run_dir / "llm_cache.sqlite")
        self._cost = CostLog(run_dir / "cost.jsonl")
        self._lock = threading.Lock()
        self._anthropic: AnthropicLLM | None = None
        self._compat: OpenAICompatLLM | None = None

    def _claude(self) -> AnthropicLLM:
        with self._lock:
            if self._anthropic is None:
                check_credentials()
                client = None
                if key := harness_api_key():
                    import anthropic

                    client = anthropic.Anthropic(api_key=key, max_retries=6)
                self._anthropic = AnthropicLLM(self._cache, self._cost, client)
            return self._anthropic

    def _open(self) -> OpenAICompatLLM:
        with self._lock:
            if self._compat is None:
                url, key = env_value(OPENAI_COMPAT_URL), env_value(OPENAI_COMPAT_KEY)
                if not (url and key):
                    raise MissingCredentialsError(
                        f"A non-Claude model needs {OPENAI_COMPAT_URL}=... and "
                        f"{OPENAI_COMPAT_KEY}=... in .env (gitignored) or the environment."
                    )
                import openai

                client = openai.OpenAI(base_url=url, api_key=key, max_retries=6)
                self._compat = OpenAICompatLLM(
                    self._cache,
                    self._cost,
                    client,
                    base_url=url,
                    service_tier=env_value(OPENAI_COMPAT_TIER),
                )
            return self._compat

    def complete(self, *, model: str, **kwargs: Any) -> Completion:
        backend = self._claude() if is_claude(model) else self._open()
        return backend.complete(model=model, **kwargs)


def default_llm(run_dir: Path = Path("runs")) -> RoutingLLM:
    return RoutingLLM(run_dir)
