"""Condition A (Claude-native memory tool) on synthetic events, with a scripted client."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import TextBlock, ThinkingBlock

from harness import run as run_cli
from harness.llm import DECISION_MODEL, SLEEP_MODEL, AnthropicLLM, CostLog, ResponseCache
from memory.base import DecisionContext, approx_tokens
from memory.native import INDEX, MEMORY_TOOL, MemoryStore, NativeMemory
from memory.registry import CONDITIONS
from pab.loader import Event, Screen, load_user
from pab.samples import SampleConfig, build_user_samples, write_jsonl
from tests.fakes import FakeLLM, ScriptedAnthropicClient, tool_use

T0 = datetime(2025, 12, 1, 9, 0, 0)


def ev(i: int, app: str = "editor.exe", summary: str = "") -> Event:
    start = T0 + timedelta(minutes=i)
    return Event(
        event_id=f"u_{i}",
        user_id="u",
        index=i,
        start=start,
        end=start + timedelta(seconds=50),
        is_llm=False,
        summary=summary or f"step {i}",
        screens=[Screen(application=app, window="notes.txt")],
    )


def ctx() -> DecisionContext:
    return DecisionContext("u", T0 + timedelta(days=1), [ev(0)])


def run(store: MemoryStore, **command: Any) -> tuple[str, bool]:
    result = store.run({"type": "tool_use", "id": "x", "name": "memory", "input": command})
    assert result["tool_use_id"] == "x"
    return result["content"], result.get("is_error", False)


def ok(store: MemoryStore, **command: Any) -> str:
    text, is_error = run(store, **command)
    assert not is_error, text
    return text


def err(store: MemoryStore, **command: Any) -> str:
    text, is_error = run(store, **command)
    assert is_error, text
    return text


# --- the file store behind the memory tool ------------------------------------------------


def test_view_of_an_empty_store_lists_the_root() -> None:
    text = ok(MemoryStore(), command="view", path="/memories")
    assert text.startswith("Here're the files and directories up to 2 levels deep in /memories")
    assert text.splitlines()[-1].endswith("\t/memories")


def test_create_view_and_view_range() -> None:
    store = MemoryStore()
    assert ok(store, command="create", path="/memories/a.md", file_text="one\ntwo\nthree\n") == (
        "File created successfully at: /memories/a.md"
    )
    text = ok(store, command="view", path="/memories/a.md")
    assert text.splitlines()[0] == "Here's the content of /memories/a.md with line numbers:"
    assert "     1\tone" in text and "     3\tthree" in text
    ranged = ok(store, command="view", path="/memories/a.md", view_range=[2, -1])
    assert "     1\tone" not in ranged and "     2\ttwo" in ranged and "     3\tthree" in ranged
    # create overwrites, as Claude's tool description says
    ok(store, command="create", path="/memories/a.md", file_text="new")
    assert store.files["/memories/a.md"] == "new"


def test_directory_view_lists_two_levels_with_sizes() -> None:
    store = MemoryStore()
    ok(store, command="create", path="/memories/MEMORY.md", file_text="x" * 2048)
    ok(store, command="create", path="/memories/topics/coding.md", file_text="c")
    ok(store, command="create", path="/memories/topics/deep/er/far.md", file_text="f")
    ok(store, command="create", path="/memories/.hidden", file_text="h")
    lines = ok(store, command="view", path="/memories").splitlines()[1:]
    paths = [line.split("\t")[1] for line in lines]
    assert paths == [
        "/memories",
        "/memories/MEMORY.md",
        "/memories/topics/",
        "/memories/topics/coding.md",
        "/memories/topics/deep/",
    ]
    assert lines[1].split("\t")[0] == "2K"


def test_str_replace() -> None:
    store = MemoryStore()
    ok(store, command="create", path="/memories/a.md", file_text="foo\nbar\nfoo\n")
    assert ok(store, command="str_replace", path="/memories/a.md", old_str="bar", new_str="baz")
    assert store.files["/memories/a.md"] == "foo\nbaz\nfoo\n"
    assert "did not appear verbatim in /memories/a.md" in err(
        store, command="str_replace", path="/memories/a.md", old_str="nope", new_str="x"
    )
    assert "Multiple occurrences of old_str `foo` in lines: 1, 3" in err(
        store, command="str_replace", path="/memories/a.md", old_str="foo", new_str="x"
    )
    ok(store, command="str_replace", path="/memories/a.md", old_str="baz\n")  # new_str optional
    assert store.files["/memories/a.md"] == "foo\nfoo\n"


def test_insert() -> None:
    store = MemoryStore()
    ok(store, command="create", path="/memories/a.md", file_text="a\nc\n")
    assert ok(store, command="insert", path="/memories/a.md", insert_line=1, insert_text="b") == (
        "The file /memories/a.md has been edited."
    )
    ok(store, command="insert", path="/memories/a.md", insert_line=0, insert_text="top\n")
    assert store.files["/memories/a.md"] == "top\na\nb\nc\n"
    assert "Invalid `insert_line` parameter: 9" in err(
        store, command="insert", path="/memories/a.md", insert_line=9, insert_text="x"
    )


def test_delete_and_rename() -> None:
    store = MemoryStore()
    ok(store, command="create", path="/memories/t/a.md", file_text="a")
    ok(store, command="create", path="/memories/b.md", file_text="b")
    assert "already exists" in err(
        store, command="rename", old_path="/memories/b.md", new_path="/memories/t/a.md"
    )
    assert ok(store, command="rename", old_path="/memories/t", new_path="/memories/u") == (
        "Successfully renamed /memories/t to /memories/u"
    )
    assert set(store.files) == {"/memories/u/a.md", "/memories/b.md"}
    assert ok(store, command="delete", path="/memories/u") == "Successfully deleted /memories/u"
    assert set(store.files) == {"/memories/b.md"}
    err(store, command="delete", path="/memories")
    err(store, command="rename", old_path="/memories", new_path="/memories/x")
    err(store, command="delete", path="/memories/gone.md")


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "/memories/../etc/passwd",
        "/memoriesx/a.md",
        "/memories\\..\\a.md",
        "/memories/%2e%2e/a.md",
        "/memories/%2E%2E/a.md",
        "memories/a.md",
    ],
)
def test_paths_outside_memories_are_rejected(path: str) -> None:
    store = MemoryStore()
    err(store, command="create", path=path, file_text="x")
    assert store.files == {}


def test_missing_paths_and_bad_commands_are_errors() -> None:
    store = MemoryStore()
    assert err(store, command="view", path="/memories/a.md") == (
        "The path /memories/a.md does not exist. Please provide a valid path."
    )
    err(store, command="teleport", path="/memories/a.md")
    err(store, command="create", path="/memories/a.md")  # no file_text


# --- the condition ---------------------------------------------------------------------------


def make(tmp_path: Path, turns: list[tuple[list[Any], str]], **kw: Any):
    client = ScriptedAnthropicClient(turns)
    llm = AnthropicLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client=client
    )
    return NativeMemory(llm, **kw), client


def done(text: str = "Saved.") -> tuple[list[Any], str]:
    return [TextBlock(type="text", text=text)], "end_turn"


def test_requires_a_multi_turn_llm() -> None:
    with pytest.raises(TypeError, match="converse"):
        NativeMemory(FakeLLM())


def test_registry_builds_native(tmp_path: Path) -> None:
    llm = AnthropicLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client=object()
    )
    memory = CONDITIONS["native"]("u", llm)
    assert isinstance(memory, NativeMemory) and memory.name == "native"


def test_wake_writes_memories_through_the_tool_loop(tmp_path: Path) -> None:
    thinking = ThinkingBlock(type="thinking", thinking="check memory", signature="sig")
    memory, client = make(
        tmp_path,
        [
            ([thinking, tool_use("t1", command="view", path="/memories")], "tool_use"),
            (
                [
                    tool_use(
                        "t2",
                        command="create",
                        path=INDEX,
                        file_text="- writing.md: 写报告时请AI润色\n",
                    ),
                    tool_use("t3", command="create", path="/etc/x", file_text="no"),
                ],
                "tool_use",
            ),
            done(),
        ],
        batch_size=3,
    )
    for i in range(2):
        memory.observe(ev(i))
    assert client.requests == []  # memory lags by up to one batch
    memory.observe(ev(2, app="WPS", summary="写报告"))
    assert [r["model"] for r in client.requests] == [DECISION_MODEL] * 3
    first = client.requests[0]
    assert first["tools"] == [MEMORY_TOOL] and first["output_config"] == {"effort": "low"}
    assert "AI chatbot" in first["system"] and "200 lines" in first["system"]
    assert ev(2, app="WPS", summary="写报告").render() in first["messages"][0]["content"]
    # every block, thinking included, goes back unchanged; then one message of tool results
    second = client.requests[1]["messages"]
    assert second[1] == {
        "role": "assistant",
        "content": [thinking.to_dict(), second[1]["content"][1]],
    }
    assert second[2]["role"] == "user" and second[2]["content"][0]["tool_use_id"] == "t1"
    results = client.requests[2]["messages"][4]["content"]
    assert [r["tool_use_id"] for r in results] == ["t2", "t3"]
    assert "is_error" not in results[0] and results[1]["is_error"] is True
    assert memory.store.files == {INDEX: "- writing.md: 写报告时请AI润色\n"}
    assert not memory.failures
    rows = (tmp_path / "cost.jsonl").read_text().splitlines()
    assert len(rows) == 3 and all('"native_wake"' in r for r in rows)


def test_wake_loop_is_capped_and_counted(tmp_path: Path) -> None:
    view = ([tool_use("t", command="view", path="/memories")], "tool_use")
    memory, client = make(tmp_path, [view] * 5, batch_size=1, max_turns=3)
    memory.observe(ev(0))
    assert len(client.requests) == 3 and memory.failures["wake"] == 1
    cut, _ = make(tmp_path / "b", [([], "max_tokens")], batch_size=1)
    cut.observe(ev(0))
    assert cut.failures["wake"] == 1


def test_recall_is_the_index_then_files_in_index_order(tmp_path: Path) -> None:
    memory, _ = make(tmp_path, [])
    memory.store.files = {
        "/memories/z_other.md": "未列出的文件",
        "/memories/b.md": "B habit",
        "/memories/a.md": "A habit",
        INDEX: "- b.md: second topic\n- /memories/a.md: third\n",
    }
    text = memory.recall(ctx(), budget_tokens=10_000)
    order = [text.index(s) for s in ("second topic", "B habit", "A habit", "未列出的文件")]
    assert order == sorted(order)
    small = memory.recall(ctx(), budget_tokens=20)
    assert approx_tokens(small) <= 20 and "second topic" in small and "A habit" not in small
    assert make(tmp_path / "e", [])[0].recall(ctx(), 1000) == ""


def test_sleep_flushes_reorganizes_and_skips_when_unchanged(tmp_path: Path) -> None:
    memory, client = make(
        tmp_path,
        [
            ([tool_use("w", command="create", path=INDEX, file_text="- 写报告\n")], "tool_use"),
            done(),
            (
                [
                    tool_use(
                        "s", command="str_replace", path=INDEX, old_str="写报告", new_str="润色"
                    )
                ],
                "tool_use",
            ),
            done(),
        ],
        batch_size=50,
    )
    memory.observe(ev(0))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=500)
    tags_models = [(r["model"], r["output_config"]["effort"]) for r in client.requests]
    assert tags_models == [(DECISION_MODEL, "low")] * 2 + [(SLEEP_MODEL, "medium")] * 2
    sleep_prompt = client.requests[2]["messages"][0]["content"]
    assert "500 tokens" in sleep_prompt and "200 lines" in sleep_prompt
    assert memory.store.files[INDEX] == "- 润色\n"
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=500)
    assert len(client.requests) == 4  # nothing changed and it fits: no call


def test_sleep_enforces_the_index_cap_and_the_budget(tmp_path: Path) -> None:
    memory, client = make(tmp_path, [done("I could not shrink it.")])
    index = "\n".join(["- keep.md: 保留", "- drop.md: 删掉"] + [f"line {i}" for i in range(300)])
    memory.store.files = {
        INDEX: index,
        "/memories/keep.md": "保留" * 500,
        "/memories/drop.md": "删掉" * 500,
        "/memories/unlisted.md": "没有列出" * 250,
    }
    memory.store.version += 1
    budget = 2000  # about 1000 tokens per topic file, ~500 for the cut index
    memory.consolidate(T0, budget_tokens=budget)
    assert len(client.requests) == 1
    assert len(memory.store.files[INDEX].splitlines()) == 200
    assert set(memory.store.files) == {INDEX, "/memories/keep.md"}
    assert memory.store_tokens <= budget


def test_condition_native_runs_end_to_end(
    two_day_user: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = tmp_path / "samples" / "eval.jsonl"
    samples.parent.mkdir()
    write_jsonl(build_user_samples(load_user(two_day_user), SampleConfig()), samples)
    topic = "/memories/chat.md"
    decision = {"evidence": "", "need_help": False, "intent": "Uncategorized"}
    client = ScriptedAnthropicClient(
        [
            (
                [
                    tool_use("a", command="create", path=INDEX, file_text=f"- {topic}: 何时问AI\n"),
                    tool_use("b", command="create", path=topic, file_text="编辑后常问 chat.exe\n"),
                ],
                "tool_use",
            ),
            done(),  # end of the wake loop that sleep flushes
            done("Already tidy."),  # sleep
        ],
        text=json.dumps({**decision, "predicted_query": "", "confidence": 0.1}),
    )
    llm = AnthropicLLM(
        ResponseCache(tmp_path / "c.sqlite"), CostLog(tmp_path / "cost.jsonl"), client=client
    )
    monkeypatch.setattr(run_cli, "default_llm", lambda: llm)
    monkeypatch.chdir(tmp_path)
    run_cli.main(
        condition="native",
        samples=samples,
        labels=tmp_path / "no_labels.jsonl",
        data_dir=two_day_user.parent,
        workers=1,
    )
    assert (tmp_path / "runs" / "native" / "decisions.jsonl").exists()
    tags = [json.loads(line)["tag"] for line in (tmp_path / "cost.jsonl").read_text().splitlines()]
    assert {"native_wake", "native_sleep", "decide"} == set(tags)
    decide_prompts = [r["messages"][0]["content"] for r in client.requests if "tools" not in r]
    assert "编辑后常问 chat.exe" not in decide_prompts[0]  # day 1: nothing remembered yet
    assert "编辑后常问 chat.exe" in decide_prompts[-1]
