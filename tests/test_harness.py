import json
from pathlib import Path

import pytest

from harness.agent import SYSTEM, VARIANTS, build_prompt, decide, parse_decision
from harness.llm import AnthropicLLM, CostLog, ResponseCache
from harness.runner import RunConfig, replay_user, run_condition
from memory.base import DecisionContext, NoMemory, approx_tokens, truncate_lines
from pab.loader import load_user
from pab.samples import SampleConfig, build_user_samples, write_jsonl
from tests.fakes import FakeAnthropicClient, FakeLLM, SpyMemory


def test_memory_never_sees_the_future(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    memory = SpyMemory()
    replay_user(log, samples, memory, FakeLLM(), RunConfig())
    observed = []
    recalls = 0
    for kind, t in memory.calls:
        if kind == "observe":
            observed.append(t)
        elif kind == "recall":
            recalls += 1
            assert observed and max(observed) < t
    assert recalls == len(samples)
    assert observed == sorted(observed)


def test_sleep_runs_at_day_boundary(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = [s for s in build_user_samples(log, SampleConfig()) if s.split == "eval"]
    memory = SpyMemory()
    replay_user(log, samples, memory, FakeLLM(), RunConfig())
    sleeps = [t for kind, t in memory.calls if kind == "sleep"]
    assert len(sleeps) == 1 and sleeps[0].date() == log.events[-1].start.date()


def test_positive_query_never_in_prompt(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = sorted(build_user_samples(log, SampleConfig()), key=lambda s: s.time)
    llm = FakeLLM()
    replay_user(log, samples, NoMemory(), llm, RunConfig())
    assert len(llm.prompts) == len(samples)
    for s, prompt in zip(samples, llm.prompts, strict=True):
        if s.need_help:
            assert s.query and s.query not in prompt
            assert s.intent_evidence and s.intent_evidence not in prompt


def test_run_condition_covers_all_samples(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    records = run_condition(
        {log.user_id: log}, samples, lambda _: NoMemory(), FakeLLM(), RunConfig()
    )
    assert {r.sample_id for r in records} == {s.sample_id for s in samples}
    assert all(r.decision.need_help is True for r in records)


def test_parse_decision_handles_bad_output() -> None:
    assert parse_decision("not json").need_help is None
    assert parse_decision('{"need_help": "yes"}').need_help is None
    d = parse_decision(
        '{"need_help": false, "intent": "翻译", "predicted_query": "", "confidence": 0.2}'
    )
    assert d.need_help is False and d.intent == "Translation"


def test_prompt_has_memory_section(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    ctx = DecisionContext(user_id="p900", time=log.events[3].start, recent=log.events[:3])
    prompt = build_prompt(ctx, "likes Python")
    assert "likes Python" in prompt and "Window title" in prompt
    assert "(nothing yet)" in build_prompt(ctx, "")


def test_llm_cache_and_cost_log(tmp_path: Path) -> None:
    client = FakeAnthropicClient()
    cost = CostLog(tmp_path / "cost.jsonl")
    llm = AnthropicLLM(ResponseCache(tmp_path / "c.sqlite"), cost, client=client)
    kwargs = dict(model="claude-haiku-5-5", system="s", prompt="p", tag="t")
    first = llm.complete(**kwargs)
    second = llm.complete(**kwargs)
    assert client.calls == 1 and not first.from_cache and second.from_cache
    assert second.text == first.text
    llm.complete(**{**kwargs, "prompt": "different"})
    assert client.calls == 2
    assert cost.total_usd() > 0
    assert len(cost.path.read_text().splitlines()) == 2


def test_truncated_responses_are_not_cached(tmp_path: Path) -> None:
    client = FakeAnthropicClient(stop_reason="max_tokens")
    llm = AnthropicLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client=client
    )
    llm.complete(model="claude-haiku-5-5", system="s", prompt="p")
    llm.complete(model="claude-haiku-5-5", system="s", prompt="p")
    assert client.calls == 2


def test_budget_helpers() -> None:
    assert approx_tokens("abcd" * 10) == 10
    assert approx_tokens("你好") == 2
    text = truncate_lines(["a" * 40] * 10, budget_tokens=25)
    assert approx_tokens(text) <= 25 and text.count("\n") == 1


def test_v1_prompt_is_frozen() -> None:
    """Changing v1 would silently invalidate every cached run; add a new variant instead."""
    v1 = VARIANTS["v1"]
    assert v1.system == SYSTEM
    assert v1.answer_lines[-1] == "- confidence: probability that need_help is true, from 0 to 1"
    assert list(v1.schema_["properties"]) == [
        "need_help",
        "intent",
        "predicted_query",
        "confidence",
    ]


def test_decide_uses_the_chosen_variant(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    ctx = DecisionContext(user_id="p900", time=log.events[3].start, recent=log.events[:3])
    llm = FakeLLM({**json.loads(FakeLLM().reply), "evidence": "typing a long report"})
    result = decide(llm, ctx, "", variant="evidence")
    assert "Most moments are ordinary work" in llm.systems[-1]
    assert list(llm.schemas[-1]["properties"])[0] == "evidence"
    assert "- evidence:" in llm.prompts[-1]
    assert result.decision.need_help is True


def test_interval_sleeps_run_during_activity(two_day_user: Path) -> None:
    from datetime import timedelta

    log = load_user(two_day_user)
    samples = [s for s in build_user_samples(log, SampleConfig()) if s.split == "eval"]
    memory = SpyMemory()
    cfg = RunConfig(sleep_interval=timedelta(minutes=3))
    replay_user(log, samples, memory, FakeLLM(), cfg)
    sleeps = [t for kind, t in memory.calls if kind == "sleep"]
    assert len(sleeps) > 1  # without the interval there is only the day-boundary sleep
    assert all(b - a >= timedelta(minutes=3) for a, b in zip(sleeps, sleeps[1:], strict=False))


def test_harness_key_comes_from_its_own_variable_or_a_local_env_file(
    tmp_path: Path, monkeypatch
) -> None:
    from harness.llm import HARNESS_KEY, harness_api_key

    monkeypatch.delenv(HARNESS_KEY, raising=False)
    env = tmp_path / ".env"
    assert harness_api_key(env) is None
    env.write_text(f"# local only\nOTHER=1\nexport {HARNESS_KEY}='from-file'\n")
    assert harness_api_key(env) == "from-file"
    env.write_text(f"{HARNESS_KEY}=\n")
    assert harness_api_key(env) is None
    monkeypatch.setenv(HARNESS_KEY, "from-env")
    assert harness_api_key(env) == "from-env"


class _FakeOpenAI:
    def __init__(self, content: str, finish: str = "stop") -> None:
        from types import SimpleNamespace as NS

        self.calls: list[dict] = []
        reply = NS(
            choices=[NS(message=NS(content=content), finish_reason=finish)],
            usage=NS(prompt_tokens=11, completion_tokens=7),
        )

        def create(**params: object) -> object:
            self.calls.append(params)
            return reply

        self.chat = NS(completions=NS(create=create))


def test_a_reply_that_copies_the_schema_around_its_answer_is_unwrapped(tmp_path) -> None:
    from harness.llm import Completion, OpenAICompatLLM, Usage, unwrap_schema_echo

    schema = {
        "type": "object",
        "properties": {"operations": {"type": "array"}},
        "required": ["operations"],
    }
    answer = {"operations": [{"op": "ADD", "id": "", "text": "likes tea"}]}
    echo = json.dumps({"type": "object", "properties": answer, "required": ["operations"]})
    assert json.loads(unwrap_schema_echo(echo, schema)) == answer
    # A proper reply and text that is not a JSON object come back as they are.
    for reply in (json.dumps(answer), "not json", "[1]"):
        assert unwrap_schema_echo(reply, schema) == reply
    # The schema alone holds no answer: what comes out is still not one.
    alone = json.loads(unwrap_schema_echo(json.dumps(schema), schema))
    assert not isinstance(alone["operations"], list)
    # An answer that happens to have a "properties" key of its own is not touched.
    own = json.dumps({"operations": [], "properties": {"operations": [1]}})
    assert unwrap_schema_echo(own, schema) == own

    cost = CostLog(tmp_path / "cost.jsonl")
    client = _FakeOpenAI(echo)
    llm = OpenAICompatLLM(ResponseCache(tmp_path / "c.sqlite"), cost, client, base_url="u")
    out = llm.complete(model="qwen", system="s", prompt="p", schema=schema)
    assert json.loads(out.text) == answer

    class _CachedBeforeTheFix:
        def get(self, key: str) -> Completion:
            return Completion(text=echo, model="qwen", stop_reason="end_turn", usage=Usage())

    old = OpenAICompatLLM(_CachedBeforeTheFix(), cost, client, base_url="u")  # type: ignore[arg-type]
    again = old.complete(model="qwen", system="s", prompt="p", schema=schema)
    assert again.from_cache and json.loads(again.text) == answer and len(client.calls) == 1


def test_openai_compat_strips_thinking_extracts_json_and_caches(tmp_path) -> None:
    from harness.llm import OpenAICompatLLM

    client = _FakeOpenAI('<think>hmm</think>Here you go:\n```json\n{"a": 1}\n```')
    cost = CostLog(tmp_path / "cost.jsonl")
    llm = OpenAICompatLLM(ResponseCache(tmp_path / "c.sqlite"), cost, client, base_url="u")
    schema = {"type": "object"}
    out = llm.complete(model="glm", system="s", prompt="p", schema=schema)
    assert out.text == '{"a": 1}'
    assert out.stop_reason == "end_turn" and out.usage.input_tokens == 11
    assert "JSON schema" in client.calls[0]["messages"][1]["content"]
    assert client.calls[0]["messages"][0] == {"role": "system", "content": "s"}
    again = llm.complete(model="glm", system="s", prompt="p", schema=schema)
    assert again.from_cache and len(client.calls) == 1
    # Another endpoint is another model: no cache hit.
    other = OpenAICompatLLM(ResponseCache(tmp_path / "c.sqlite"), cost, client, base_url="v")
    assert not other.complete(model="glm", system="s", prompt="p", schema=schema).from_cache


def test_openai_compat_does_not_cache_cut_off_replies(tmp_path) -> None:
    from harness.llm import OpenAICompatLLM

    client = _FakeOpenAI("partial", finish="length")
    llm = OpenAICompatLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client
    )
    assert llm.complete(model="m", system="s", prompt="p").stop_reason == "max_tokens"
    llm.complete(model="m", system="s", prompt="p")
    assert len(client.calls) == 2


def test_openai_compat_sends_effort_and_service_tier(tmp_path) -> None:
    from harness.llm import OpenAICompatLLM

    client = _FakeOpenAI("391")
    cache = ResponseCache(tmp_path / "c.sqlite")
    cost = CostLog(tmp_path / "cost.jsonl")
    llm = OpenAICompatLLM(cache, cost, client, base_url="u", service_tier="balanced")
    llm.complete(model="glm", system="s", prompt="p", effort="minimal")
    print("request sent:", client.calls[0])
    assert client.calls[0]["reasoning_effort"] == "minimal"
    assert client.calls[0]["service_tier"] == "balanced"
    # Effort changes the answer, so it is part of the cache key; the tier only changes the
    # queue, so the same request on another tier is served from the cache.
    llm.complete(model="glm", system="s", prompt="p", effort="low")
    assert len(client.calls) == 2
    other_tier = OpenAICompatLLM(cache, cost, client, base_url="u", service_tier="asap")
    assert other_tier.complete(model="glm", system="s", prompt="p", effort="minimal").from_cache
    # No effort, no tier: the request carries neither field.
    OpenAICompatLLM(cache, cost, client, base_url="u").complete(model="glm", system="s", prompt="q")
    assert "reasoning_effort" not in client.calls[-1] and "service_tier" not in client.calls[-1]


class _FakeBackground:
    """Mimics ``client.responses`` for background (flex) requests: queued, then the given
    sequence of statuses on each ``retrieve``; an exception in the sequence is raised by that
    retrieve instead."""

    def __init__(
        self,
        statuses: list[str | BaseException],
        text: str = "391",
        incomplete: str | None = None,
    ):
        from types import SimpleNamespace as NS

        self.created: list[dict] = []
        self.retrieved: list[str] = []
        self.cancelled: list[str] = []
        self._statuses = statuses

        def response(status: str) -> object:
            return NS(
                id="resp_1",
                status=status,
                output_text=text if status in ("completed", "incomplete") else "",
                incomplete_details=NS(reason=incomplete) if incomplete else None,
                error=NS(code="server_error", message="boom") if status == "failed" else None,
                usage=NS(input_tokens=35, output_tokens=4),
            )

        def create(**params: object) -> object:
            self.created.append(params)
            return response("queued")

        def retrieve(response_id: str) -> object:
            self.retrieved.append(response_id)
            status = self._statuses[len(self.retrieved) - 1]
            if isinstance(status, BaseException):
                raise status
            return response(status)

        def cancel(response_id: str) -> object:
            self.cancelled.append(response_id)
            return response("cancelled")

        self.responses = NS(create=create, retrieve=retrieve, cancel=cancel)
        self.chat = NS(completions=NS(create=self._no_sync))

    @staticmethod
    def _no_sync(**_: object) -> object:
        raise AssertionError("a flex request must not use synchronous chat completions")


def _flex_llm(tmp_path, client):
    """A flex-tier client whose clock advances only while it sleeps between polls."""
    from harness.llm import OpenAICompatLLM

    naps: list[float] = []
    llm = OpenAICompatLLM(
        ResponseCache(tmp_path / "c.sqlite"),
        CostLog(tmp_path / "cost.jsonl"),
        client,
        base_url="u",
        service_tier="flex",
        sleep=naps.append,
        clock=lambda: sum(naps),
    )
    return llm, naps


def test_flex_tier_runs_as_a_polled_background_response(tmp_path) -> None:
    client = _FakeBackground(["in_progress", "completed"], text="<think>x</think>391")
    llm, naps = _flex_llm(tmp_path, client)
    out = llm.complete(model="qwen", system="s", prompt="p", max_tokens=99, effort="minimal")
    print("background request:", client.created[0], "polls:", client.retrieved, "naps:", naps)
    assert client.created[0] == {
        "model": "qwen",
        "instructions": "s",
        "input": "p",
        "max_output_tokens": 99,
        "temperature": 0,
        "reasoning": {"effort": "minimal"},
        "background": True,
        "service_tier": "flex",
    }
    assert client.retrieved == ["resp_1", "resp_1"] and len(naps) == 2
    assert out.text == "391" and out.stop_reason == "end_turn" and not client.cancelled
    assert (out.usage.input_tokens, out.usage.output_tokens) == (35, 4)
    again = llm.complete(model="qwen", system="s", prompt="p", max_tokens=99, effort="minimal")
    assert again.from_cache
    # Without an effort the background request carries no reasoning settings.
    plain = _FakeBackground(["completed"])
    _flex_llm(tmp_path / "plain", plain)[0].complete(model="qwen", system="s", prompt="p")
    assert "reasoning" not in plain.created[0]


@pytest.mark.parametrize(
    ("reason", "stop_reason"),
    [("max_output_tokens", "max_tokens"), ("content_filter", "refusal"), (None, "incomplete")],
)
def test_flex_cut_off_is_never_read_as_finished_nor_cached(
    tmp_path, reason: str | None, stop_reason: str
) -> None:
    client = _FakeBackground(["incomplete", "incomplete"], incomplete=reason)
    llm, _ = _flex_llm(tmp_path, client)
    assert llm.complete(model="qwen", system="s", prompt="p").stop_reason == stop_reason
    llm.complete(model="qwen", system="s", prompt="p")
    assert len(client.created) == 2


def test_flex_failed_response_raises(tmp_path) -> None:
    from harness.llm import BackgroundResponseError

    client = _FakeBackground(["failed"])
    llm, _ = _flex_llm(tmp_path, client)
    with pytest.raises(BackgroundResponseError, match="failed.*boom"):
        llm.complete(model="qwen", system="s", prompt="p")
    assert client.cancelled == []  # already over on the server


def test_flex_gives_up_after_the_deadline_and_cancels(tmp_path) -> None:
    from harness.llm import BACKGROUND_DEADLINE_SECONDS, POLL_SECONDS, BackgroundResponseError

    polls = int(BACKGROUND_DEADLINE_SECONDS / POLL_SECONDS) + 1
    client = _FakeBackground(["queued"] * polls)
    llm, naps = _flex_llm(tmp_path, client)
    with pytest.raises(BackgroundResponseError, match="still queued"):
        llm.complete(model="qwen", system="s", prompt="p")
    print(f"gave up after {sum(naps):.0f}s of polling; cancelled {client.cancelled}")
    assert sum(naps) == BACKGROUND_DEADLINE_SECONDS
    assert client.cancelled == ["resp_1"]


def _outage() -> Exception:
    """What the OpenAI SDK raises once its own retries of a dropped connection run out."""
    import httpx2
    import openai

    return openai.APIConnectionError(request=httpx2.Request("GET", "https://endpoint.test/r"))


def _http_error(status: int) -> Exception:
    """What the OpenAI SDK raises for an HTTP error status (after retrying 429 and 5xx)."""
    import httpx2
    import openai

    request = httpx2.Request("GET", "https://endpoint.test/r")
    error_class = {
        401: openai.AuthenticationError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
        503: openai.InternalServerError,
    }[status]
    return error_class("boom", response=httpx2.Response(status, request=request), body=None)


def test_flex_rides_out_a_few_failed_polls_with_backoff(tmp_path) -> None:
    from harness.llm import POLL_BACKOFF_MAX_SECONDS, POLL_FAILURES_TOLERATED, POLL_SECONDS

    failures = [_outage(), _http_error(503), _http_error(429)]
    failures += [_outage()] * (POLL_FAILURES_TOLERATED - len(failures))
    client = _FakeBackground(["in_progress", *failures, "completed"])
    llm, naps = _flex_llm(tmp_path, client)
    out = llm.complete(model="qwen", system="s", prompt="p")
    print(f"{len(failures)} failed polls in a row, then done; naps between polls: {naps}")
    assert out.text == "391" and out.stop_reason == "end_turn" and not client.cancelled
    # One plain wait, one after the good poll, then each failure doubles the wait, up to a cap.
    backoff = [min(POLL_SECONDS * 2**k, POLL_BACKOFF_MAX_SECONDS) for k in range(1, 6)]
    assert naps == [POLL_SECONDS, POLL_SECONDS, *backoff[: len(failures)]]
    assert naps[-1] == POLL_BACKOFF_MAX_SECONDS  # the cap is reached within the tolerance


def test_flex_counts_only_failed_polls_in_a_row(tmp_path) -> None:
    from harness.llm import POLL_FAILURES_TOLERATED, POLL_SECONDS

    burst = [_outage()] * POLL_FAILURES_TOLERATED
    client = _FakeBackground([*burst, "in_progress", *burst, "completed"])
    llm, naps = _flex_llm(tmp_path, client)
    out = llm.complete(model="qwen", system="s", prompt="p")
    print(f"two bursts of {len(burst)} failures around one good poll; naps: {naps}")
    assert out.stop_reason == "end_turn" and not client.cancelled
    assert naps[len(burst) + 1] == POLL_SECONDS  # a good poll resets the backoff


def test_flex_gives_up_and_cancels_after_too_many_failed_polls(tmp_path) -> None:
    from harness.llm import POLL_FAILURES_TOLERATED, BackgroundResponseError

    client = _FakeBackground(["in_progress"] + [_outage()] * (POLL_FAILURES_TOLERATED + 1))
    llm, naps = _flex_llm(tmp_path, client)
    with pytest.raises(BackgroundResponseError, match="failed polls in a row") as raised:
        llm.complete(model="qwen", system="s", prompt="p")
    print(f"gave up: {raised.value}; caused by {raised.value.__cause__!r}; naps {naps}")
    assert isinstance(raised.value.__cause__, type(_outage()))
    assert len(client.retrieved) == POLL_FAILURES_TOLERATED + 2
    assert client.cancelled == ["resp_1"]


@pytest.mark.parametrize("status", [401, 404])
def test_flex_cancels_at_once_when_a_poll_fails_for_good(tmp_path, status: int) -> None:
    """An error that waiting cannot fix (bad key, unknown response) is not retried."""
    client = _FakeBackground(["in_progress", _http_error(status)])
    llm, _ = _flex_llm(tmp_path, client)
    with pytest.raises(type(_http_error(status))):
        llm.complete(model="qwen", system="s", prompt="p")
    assert len(client.retrieved) == 2 and client.cancelled == ["resp_1"]


def test_flex_cancels_even_when_a_poll_reply_is_malformed(tmp_path) -> None:
    """A proxy page served with status 200 comes back from the SDK as a plain string."""
    client = _FakeBackground(["in_progress"])
    retrieve = client.responses.retrieve
    client.responses.retrieve = lambda response_id: (retrieve(response_id), "<html>")[1]
    llm, _ = _flex_llm(tmp_path, client)
    with pytest.raises(AttributeError):
        llm.complete(model="qwen", system="s", prompt="p")
    assert client.cancelled == ["resp_1"]


def test_flex_cancels_the_response_when_polling_is_interrupted(tmp_path) -> None:
    client = _FakeBackground(["in_progress", KeyboardInterrupt()])
    llm, _ = _flex_llm(tmp_path, client)
    with pytest.raises(KeyboardInterrupt):
        llm.complete(model="qwen", system="s", prompt="p")
    assert client.cancelled == ["resp_1"]


def test_routing_reads_the_service_tier_from_env(tmp_path, monkeypatch) -> None:
    from harness.llm import OPENAI_COMPAT_KEY, OPENAI_COMPAT_TIER, OPENAI_COMPAT_URL, RoutingLLM

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(OPENAI_COMPAT_URL, "http://localhost:1/v1")
    monkeypatch.setenv(OPENAI_COMPAT_KEY, "EMPTY")
    monkeypatch.setenv(OPENAI_COMPAT_TIER, "flex")
    assert RoutingLLM(tmp_path / "runs")._open()._service_tier == "flex"
    monkeypatch.delenv(OPENAI_COMPAT_TIER)
    assert RoutingLLM(tmp_path / "runs")._open()._service_tier is None


def test_routing_needs_only_the_credentials_it_uses(tmp_path, monkeypatch) -> None:
    import pytest

    from harness.llm import (
        OPENAI_COMPAT_KEY,
        OPENAI_COMPAT_URL,
        MissingCredentialsError,
        RoutingLLM,
        is_claude,
    )

    assert is_claude("claude-haiku-5-5") and not is_claude("glm-4")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(OPENAI_COMPAT_KEY, raising=False)
    monkeypatch.delenv(OPENAI_COMPAT_URL, raising=False)
    llm = RoutingLLM(tmp_path / "runs")
    with pytest.raises(MissingCredentialsError, match=OPENAI_COMPAT_URL):
        llm.complete(model="glm-4", system="s", prompt="p")


def test_decision_query_defaults_to_recent_activity_and_can_be_explicit() -> None:
    from datetime import datetime

    from memory.base import DecisionContext
    from tests.test_selfedit import ev

    e = ev(1, summary="writes notes")
    ctx = DecisionContext("u", datetime(2025, 1, 1), [e, e])
    assert e.query_text == f"{e.application} {e.window} {e.summary}"
    assert ctx.query_text == f"{e.query_text}\n{e.query_text}"
    assert DecisionContext("u", datetime(2025, 1, 1), [e], query="q?").query_text == "q?"


def test_reasoning_gets_room_on_top_of_the_answer_cap_without_changing_the_cache_key(
    tmp_path,
) -> None:
    from harness.llm import REASONING_ROOM, OpenAICompatLLM

    client = _FakeOpenAI("ok")
    llm = OpenAICompatLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client
    )
    sent = []
    for effort in (None, "minimal", "medium"):
        llm.complete(model="m", system="s", prompt="p", max_tokens=1000, effort=effort)
        sent.append(client.calls[-1]["max_tokens"])
    assert sent == [1000, 1000, 1000 + REASONING_ROOM["medium"]]
    # The room is not part of the request identity: changing it later keeps cached answers.
    REASONING_ROOM["medium"] += 1
    try:
        again = llm.complete(model="m", system="s", prompt="p", max_tokens=1000, effort="medium")
    finally:
        REASONING_ROOM["medium"] -= 1
    assert again.from_cache


def test_decision_model_is_used_recorded_and_priced(two_day_user: Path) -> None:
    from evaluation.report import summarize
    from harness.llm import Usage

    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    llm = FakeLLM()
    records = replay_user(log, samples, NoMemory(), llm, RunConfig(decision_model=model))
    assert set(llm.models) == {model}
    assert {r.model for r in records} == {model}
    billed = [
        r.model_copy(update={"usage": Usage(input_tokens=1_000_000), "from_cache": False})
        for r in records
    ]
    assert summarize(billed, {}).usd == pytest.approx(0.09 * len(billed))


def _run_cli(two_day_user: Path, tmp_path: Path, monkeypatch, **options) -> tuple[FakeLLM, dict]:
    """Run ``harness.run`` end to end on the synthetic user, with a fake LLM."""
    from harness import run

    samples = tmp_path / "samples.jsonl"
    write_jsonl(build_user_samples(load_user(two_day_user), SampleConfig()), samples)
    llm = FakeLLM()
    monkeypatch.setattr(run, "default_llm", lambda: llm)
    monkeypatch.chdir(tmp_path)
    run.main(
        condition="evict-lru",
        name="cli",
        samples=samples,
        labels=tmp_path / "no-labels.jsonl",
        data_dir=two_day_user.parent,
        workers=1,
        **options,
    )
    return llm, json.loads((tmp_path / "runs" / "cli" / "config.json").read_text())


def test_run_has_the_model_under_test_write_its_notes_and_decide(
    two_day_user: Path, tmp_path: Path, monkeypatch
) -> None:
    from harness.llm import OPENAI_COMPAT_TIER

    monkeypatch.setenv(OPENAI_COMPAT_TIER, "flex")
    llm, config = _run_cli(
        two_day_user, tmp_path, monkeypatch, model="model-under-test", effort="minimal"
    )
    assert len(set(llm.systems)) == 2, "expected both note-writing and decision calls"
    assert set(llm.models) == {"model-under-test"}
    assert set(llm.efforts) == {"minimal"}
    assert config["decision_model"] == config["memory_model"] == "model-under-test"
    assert config["decision_effort"] == config["memory_effort"] == "minimal"
    assert config["service_tier"] == "flex"


def test_run_without_effort_keeps_the_earlier_settings(
    two_day_user: Path, tmp_path: Path, monkeypatch
) -> None:
    from harness.llm import DECISION_MODEL

    llm, config = _run_cli(two_day_user, tmp_path, monkeypatch)
    assert set(llm.models) == {DECISION_MODEL}
    assert set(llm.efforts) == {"low"}
    assert config["decision_effort"] == "low" and config["memory_effort"] is None
    assert config["service_tier"] is None, "Claude models have no service tier"


def test_decisions_in_flight_change_only_the_wall_clock(two_day_user: Path) -> None:
    """A decision never feeds back into the memory, so sending several per user at once gives
    the same records, and the memory sees the same calls in the same order."""
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    runs = {}
    assert RunConfig().decision_workers == 1, "one at a time unless a run asks for more"
    for workers in (1, 4):
        memory = SpyMemory()
        records = replay_user(log, samples, memory, FakeLLM(), RunConfig(decision_workers=workers))
        runs[workers] = ([r.model_dump() for r in records], memory.calls)
    assert len(runs[1][0]) == len(samples) > 2
    assert runs[4] == runs[1]


def test_decisions_are_sent_concurrently_when_asked(two_day_user: Path) -> None:
    """The first two decisions must be in flight together, or the barrier times out."""
    import threading

    class TwoAtOnce(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self.barrier = threading.Barrier(2, timeout=5)
            self.lock = threading.Lock()
            self.waiting = 2

        def complete(self, **kwargs):
            with self.lock:
                wait, self.waiting = self.waiting > 0, self.waiting - 1
            if wait:
                self.barrier.wait()
            return super().complete(**kwargs)

    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    records = replay_user(log, samples, NoMemory(), TwoAtOnce(), RunConfig(decision_workers=2))
    assert len(records) == len(samples)
