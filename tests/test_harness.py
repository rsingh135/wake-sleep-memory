import json
from pathlib import Path

from anthropic.types import ThinkingBlock

from harness.agent import SYSTEM, VARIANTS, build_prompt, decide, parse_decision
from harness.llm import AnthropicLLM, CostLog, ResponseCache
from harness.runner import RunConfig, replay_user, run_condition
from memory.base import DecisionContext, NoMemory, approx_tokens, truncate_lines
from pab.loader import load_user
from pab.samples import SampleConfig, build_user_samples
from tests.fakes import (
    FakeAnthropicClient,
    FakeLLM,
    ScriptedAnthropicClient,
    SpyMemory,
    tool_use,
)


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


MEMORY_TOOL = {"type": "memory_20250818", "name": "memory"}


def _converse_llm(tmp_path: Path, client: ScriptedAnthropicClient) -> AnthropicLLM:
    return AnthropicLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client=client
    )


def test_converse_returns_plain_blocks_and_caches_tool_turns(tmp_path: Path) -> None:
    thinking = ThinkingBlock(type="thinking", thinking="look first", signature="sig")
    view = tool_use("t1", command="view", path="/memories")
    client = ScriptedAnthropicClient([([thinking, view], "tool_use")])
    llm = _converse_llm(tmp_path, client)
    kwargs = dict(
        model="claude-haiku-5-5",
        system="s",
        messages=[{"role": "user", "content": "events"}],
        tools=[MEMORY_TOOL],
        max_tokens=4096,
        effort="low",
        tag="native_wake",
    )
    first = llm.converse(**kwargs)
    assert first.stop_reason == "tool_use" and not first.from_cache
    assert first.content == [
        {"type": "thinking", "thinking": "look first", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "memory", "input": view.input},
    ]
    request = client.requests[0]
    assert request["tools"] == [MEMORY_TOOL] and request["output_config"] == {"effort": "low"}
    assert "thinking" not in request and "tool_choice" not in request
    second = llm.converse(**kwargs)
    assert len(client.requests) == 1 and second.from_cache and second.content == first.content
    rows = [json.loads(line) for line in (tmp_path / "cost.jsonl").read_text().splitlines()]
    assert [r["tag"] for r in rows] == ["native_wake"] and rows[0]["usd"] > 0
    # the next turn (longer history) is a new request
    llm.converse(
        **{
            **kwargs,
            "messages": [*kwargs["messages"], {"role": "assistant", "content": first.content}],
        }
    )
    assert len(client.requests) == 2


def test_converse_does_not_cache_cut_off_turns(tmp_path: Path) -> None:
    client = ScriptedAnthropicClient([([], "max_tokens"), ([], "max_tokens")])
    llm = _converse_llm(tmp_path, client)
    kwargs = dict(model="claude-haiku-5-5", system="s", messages=[], tools=[MEMORY_TOOL])
    assert llm.converse(**kwargs).stop_reason == "max_tokens"
    llm.converse(**kwargs)
    assert len(client.requests) == 2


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
