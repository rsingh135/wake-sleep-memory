"""Condition B (self-editing memory) on synthetic events, with a scripted LLM."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from harness.llm import DECISION_MODEL, SLEEP_MODEL, Completion, Usage
from harness.runner import RunConfig, replay_user
from memory.base import DecisionContext, approx_tokens
from memory.registry import CONDITIONS
from memory.selfedit import SelfEditMemory
from pab.loader import Event, Screen, load_user
from pab.samples import SampleConfig, build_user_samples

T0 = datetime(2025, 12, 1, 9, 0, 0)
DECISION = {"need_help": False, "intent": "Uncategorized", "predicted_query": "", "confidence": 0.1}


class ScriptedLLM:
    """Serves queued replies per call tag and records every call."""

    def __init__(self, extract: list[Any] | None = None, sleep: list[Any] | None = None) -> None:
        self.queues = {"selfedit_extract": list(extract or []), "selfedit_sleep": list(sleep or [])}
        self.calls: list[tuple[str, str, str]] = []  # (tag, model, prompt)
        self.kwargs: list[dict[str, Any]] = []

    def complete(self, *, model: str, system: str, prompt: str, tag: str = "", **kw: Any):
        self.calls.append((tag, model, prompt))
        self.kwargs.append(kw)
        queue = self.queues.get(tag)
        if queue is None:
            reply: Any = DECISION
        elif queue:
            reply = queue.pop(0)
        else:
            reply = {"operations": []} if tag == "selfedit_extract" else '{"memories": null}'
        if isinstance(reply, Completion):
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return Completion(text=text, model=model, usage=Usage(input_tokens=10))

    def tags(self) -> list[str]:
        return [tag for tag, _, _ in self.calls]


def ev(i: int, app: str = "editor.exe", window: str = "notes.txt", summary: str = "") -> Event:
    start = T0 + timedelta(minutes=i)
    return Event(
        event_id=f"u_{i}",
        user_id="u",
        index=i,
        start=start,
        end=start + timedelta(seconds=50),
        is_llm=False,
        summary=summary or f"step {i}",
        screens=[Screen(application=app, window=window)],
    )


def ops(*items: tuple[str, int, str]) -> dict:
    return {"operations": [{"op": o, "id": i, "text": t} for o, i, t in items]}


def ctx_for(*recent: Event) -> DecisionContext:
    return DecisionContext("u", recent[-1].end + timedelta(seconds=1), list(recent))


def texts(memory: SelfEditMemory) -> list[str]:
    return [item.text for item in memory.items]


# --- wake: batched extraction ------------------------------------------------------------


def test_extraction_waits_for_a_full_batch() -> None:
    llm = ScriptedLLM()
    memory = SelfEditMemory(llm, batch_size=3)
    memory.observe(ev(1))
    memory.observe(ev(2))
    assert llm.calls == []
    memory.observe(ev(3))
    assert llm.tags() == ["selfedit_extract"]
    tag, model, prompt = llm.calls[0]
    assert model == DECISION_MODEL
    for i in (1, 2, 3):
        assert f"step {i}" in prompt


def test_operations_add_update_and_delete() -> None:
    llm = ScriptedLLM(
        extract=[
            ops(
                ("ADD", 0, "asks AI to translate drafts"), ("ADD", 0, "never asks in spreadsheets")
            ),
            ops(
                ("UPDATE", 1, "asks AI to polish and translate drafts"),
                ("DELETE", 2, ""),
                ("UPDATE", 99, "unknown id is ignored"),
                ("DELETE", 98, ""),
                ("ADD", 0, "asks about code errors in VS Code"),
            ),
        ]
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    assert texts(memory) == ["asks AI to translate drafts", "never asks in spreadsheets"]
    memory.observe(ev(2))
    assert texts(memory) == [
        "asks AI to polish and translate drafts",
        "asks about code errors in VS Code",
    ]


def test_bad_extraction_output_changes_nothing() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", 0, "keeps me")), "not json", {"operations": "x"}])
    memory = SelfEditMemory(llm, batch_size=1)
    for i in (1, 2, 3):
        memory.observe(ev(i))
    assert texts(memory) == ["keeps me"]


def test_next_batch_sees_store_and_only_recent_context() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", 0, "drafts in WPS then asks AI"))])
    memory = SelfEditMemory(llm, batch_size=4, context_events=2)
    for i in range(1, 9):
        memory.observe(ev(i))
    assert llm.tags() == ["selfedit_extract", "selfedit_extract"]
    second = llm.calls[1][2]
    lines = second.splitlines()
    shown = [i for i in range(1, 9) if any(ln.endswith(f"| step {i}") for ln in lines)]
    assert "drafts in WPS then asks AI" in second
    assert shown == [3, 4, 5, 6, 7, 8]  # tail of the previous batch as context, then the batch
    # the new batch is listed after the context
    assert second.index("step 4") < second.index("step 5")


# --- sleep: rewrite under the store budget -------------------------------------------------


def test_sleep_processes_buffered_events_then_rewrites() -> None:
    llm = ScriptedLLM(
        extract=[ops(("ADD", 0, "a"), ("ADD", 0, "b"))],
        sleep=[{"memories": ["merged habit"]}],
    )
    memory = SelfEditMemory(llm, batch_size=50)
    memory.observe(ev(1))
    memory.observe(ev(2))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    assert llm.tags() == ["selfedit_extract", "selfedit_sleep"]
    tag, model, prompt = llm.calls[1]
    assert model == SLEEP_MODEL
    assert {"- [new] a", "- [new] b"} <= set(prompt.splitlines())
    assert texts(memory) == ["merged habit"]


def test_sleep_output_over_budget_is_cut_to_fit() -> None:
    long = [f"habit number {i} " + "x" * 200 for i in range(10)]
    llm = ScriptedLLM(extract=[ops(("ADD", 0, "seed"))], sleep=[{"memories": long}])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=200)
    assert 0 < len(memory.items) < 10
    assert approx_tokens("\n".join(texts(memory))) <= 200
    assert texts(memory) == long[: len(memory.items)]  # keeps the model's order


def test_bad_sleep_output_keeps_store_within_budget() -> None:
    adds = [("ADD", 0, f"habit {i} " + "y" * 80) for i in range(6)]
    llm = ScriptedLLM(extract=[ops(*adds)], sleep=["not json"])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=60)
    assert memory.items and memory.store_tokens <= 60
    assert texts(memory)[0].startswith("habit 0")


def test_sleep_with_nothing_stored_makes_no_calls() -> None:
    llm = ScriptedLLM()
    memory = SelfEditMemory(llm)
    memory.consolidate(T0, budget_tokens=1000)
    assert llm.calls == []


def test_ids_stay_unique_after_sleep() -> None:
    llm = ScriptedLLM(
        extract=[ops(("ADD", 0, "old")), ops(("ADD", 0, "new"), ("UPDATE", 1, "first, edited"))],
        sleep=[{"memories": ["first", "second"]}],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))
    ids = [item.id for item in memory.items]
    assert len(ids) == len(set(ids)) == 3
    assert texts(memory) == ["first, edited", "second", "new"]


def test_empty_sleep_result_keeps_the_store() -> None:
    for reply in ({"memories": []}, {"memories": ["  ", ""]}):
        llm = ScriptedLLM(extract=[ops(("ADD", 0, "keep me"))], sleep=[reply])
        memory = SelfEditMemory(llm, batch_size=1)
        memory.observe(ev(1))
        memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
        assert texts(memory) == ["keep me"]
        assert memory.failures["sleep"] == 1


def test_sleep_prompt_marks_what_changed_since_the_last_sleep() -> None:
    llm = ScriptedLLM(
        extract=[ops(("ADD", 0, "old")), ops(("UPDATE", 1, "first, edited"), ("ADD", 0, "new"))],
        sleep=[{"memories": ["first", "second"]}],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=1000)
    second_sleep = llm.calls[-1][2].splitlines()
    assert "- [new] first, edited" in second_sleep
    assert "- [new] new" in second_sleep
    assert "- second" in second_sleep


def test_sleep_is_skipped_when_nothing_changed() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", 0, "habit"))], sleep=[{"memories": ["habit"]}])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))  # extraction returns no operations
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=1000)
    assert llm.tags() == ["selfedit_extract", "selfedit_sleep", "selfedit_extract"]


def test_sleep_output_room_grows_with_the_budget() -> None:
    for budget in (8_000, 30_000):
        llm = ScriptedLLM(extract=[ops(("ADD", 0, "habit"))])
        memory = SelfEditMemory(llm, batch_size=1)
        memory.observe(ev(1))
        memory.consolidate(T0 + timedelta(days=1), budget_tokens=budget)
        assert llm.kwargs[-1]["max_tokens"] > budget


def test_short_flush_keeps_a_full_context_tail() -> None:
    llm = ScriptedLLM()
    memory = SelfEditMemory(llm, batch_size=4, context_events=3)
    for i in range(1, 6):
        memory.observe(ev(i))  # batch 1-4, then 5 waits in the buffer
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)  # flushes [5]
    for i in range(6, 10):
        memory.observe(ev(i))
    lines = llm.calls[-1][2].splitlines()
    shown = [i for i in range(1, 10) if any(ln.endswith(f"| step {i}") for ln in lines)]
    assert shown == [3, 4, 5, 6, 7, 8, 9]


def test_unusable_or_cut_off_replies_are_counted() -> None:
    cut = Completion(text='{"operations": [', model="m", usage=Usage(), stop_reason="max_tokens")
    llm = ScriptedLLM(extract=["not json", cut, ops(("ADD", 0, "ok"))])
    memory = SelfEditMemory(llm, batch_size=1)
    for i in (1, 2, 3):
        memory.observe(ev(i))
    assert memory.failures["extract"] == 2
    assert texts(memory) == ["ok"]


# --- recall --------------------------------------------------------------------------------


def test_recall_ignores_terms_every_memory_shares() -> None:
    memory = _stocked(
        "asks ai in chat.exe and word.exe",  # matches only the generic "ai" and "exe"
        "reads news in browser",  # matches the specific "news" and "browser"
        "uses ai in excel.exe",
    )
    text = memory.recall(ctx_for(ev(10, app="browser.exe", window="ai news")), 1000)
    assert text.splitlines()[0] == "- reads news in browser"


def _stocked(*habits: str) -> SelfEditMemory:
    llm = ScriptedLLM(extract=[ops(*[("ADD", 0, h) for h in habits])])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(0))
    return memory


def test_recall_puts_memories_about_the_current_app_first() -> None:
    memory = _stocked(
        "in editor.exe writes notes without asking AI",
        "in browser.exe asks AI to summarize long articles",
        "uses excel.exe for budgets",
    )
    text = memory.recall(ctx_for(ev(10, app="browser.exe", window="Long article")), 1000)
    lines = text.splitlines()
    assert lines[0] == "- in browser.exe asks AI to summarize long articles"
    assert len(lines) == 3


def test_recall_matches_chinese_text() -> None:
    memory = _stocked("写代码时会问AI报错", "编辑销售表格时常请AI写公式")
    text = memory.recall(ctx_for(ev(10, app="et.exe", window="销售表格.xlsx")), 1000)
    assert text.splitlines()[0] == "- 编辑销售表格时常请AI写公式"


def test_recall_fits_budget() -> None:
    memory = _stocked(*[f"habit {i} " + "z" * 60 for i in range(20)])
    text = memory.recall(ctx_for(ev(10)), budget_tokens=50)
    assert text and approx_tokens(text) <= 50


def test_recall_from_empty_memory_is_empty() -> None:
    assert SelfEditMemory(ScriptedLLM()).recall(ctx_for(ev(1)), 1000) == ""


# --- harness integration -------------------------------------------------------------------


def test_selfedit_runs_through_the_harness(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    llm = ScriptedLLM(
        extract=[ops(("ADD", 0, "after editing notes, asks chat.exe how to do things"))] * 20,
        sleep=[{"memories": ["after editing notes, asks chat.exe how to do things"]}],
    )
    memory = CONDITIONS["selfedit"]("p900", llm)
    assert memory.name == "selfedit"
    records = replay_user(log, samples, memory, llm, RunConfig())
    assert len(records) == len(samples)
    assert any(r.memory_tokens > 0 for r in records)
    decide_prompts = [p for tag, _, p in llm.calls if tag == "decide"]
    assert any("asks chat.exe how to do things" in p for p in decide_prompts)
