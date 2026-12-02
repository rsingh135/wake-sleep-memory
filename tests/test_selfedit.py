"""Condition B (self-editing memory) on synthetic events, with a scripted LLM."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from harness.llm import DECISION_MODEL, SLEEP_MODEL, Completion, Usage
from harness.runner import RunConfig, replay_user
from memory.base import DecisionContext, approx_tokens
from memory.items import MemoryItem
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
        self.systems: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    def complete(self, *, model: str, system: str, prompt: str, tag: str = "", **kw: Any):
        self.calls.append((tag, model, prompt))
        self.systems.append(system)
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


def ops(*items: tuple[str, str, str]) -> dict:
    return {"operations": [{"op": o, "id": i, "text": t} for o, i, t in items]}


def rewrite(*memories: str | tuple[str, list[str]]) -> dict:
    """A sleep reply; a bare string is a memory based on no earlier item."""
    out = [(m, []) if isinstance(m, str) else m for m in memories]
    return {"memories": [{"text": t, "from": src} for t, src in out]}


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
                ("ADD", "", "asks AI to translate drafts"),
                ("ADD", "", "never asks in spreadsheets"),
            ),
            ops(
                ("UPDATE", "m1", "asks AI to polish and translate drafts"),
                ("DELETE", "m2", ""),
                ("UPDATE", "m99", "unknown id is ignored"),
                ("DELETE", "m98", ""),
                ("ADD", "", "asks about code errors in VS Code"),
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
    bad = ["not json", "not json", {"operations": "x"}, {"operations": "x"}]
    llm = ScriptedLLM(extract=[ops(("ADD", "", "keeps me")), *bad])
    memory = SelfEditMemory(llm, batch_size=1)
    for i in (1, 2, 3):
        memory.observe(ev(i))
    assert texts(memory) == ["keeps me"]


def test_next_batch_sees_store_and_only_recent_context() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", "", "drafts in WPS then asks AI"))])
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
        extract=[ops(("ADD", "", "a"), ("ADD", "", "b"))],
        sleep=[rewrite(("merged habit", ["m1", "m2"]))],
    )
    memory = SelfEditMemory(llm, batch_size=50)
    memory.observe(ev(1))
    memory.observe(ev(2))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    assert llm.tags() == ["selfedit_extract", "selfedit_sleep"]
    tag, model, prompt = llm.calls[1]
    assert model == SLEEP_MODEL
    assert {"- [m1] [new] a", "- [m2] [new] b"} <= set(prompt.splitlines())
    assert texts(memory) == ["merged habit"]


def test_sleep_output_over_budget_is_cut_to_fit() -> None:
    long = [f"habit number {i} " + "x" * 200 for i in range(10)]
    llm = ScriptedLLM(extract=[ops(("ADD", "", "seed"))], sleep=[rewrite(*long)])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=200)
    assert 0 < len(memory.items) < 10
    assert approx_tokens("\n".join(texts(memory))) <= 200
    assert texts(memory) == long[: len(memory.items)]  # keeps the model's order


def test_bad_sleep_output_keeps_store_within_budget() -> None:
    adds = [("ADD", "", f"habit {i} " + "y" * 80) for i in range(6)]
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
        extract=[
            ops(("ADD", "", "old")),
            ops(("ADD", "", "new"), ("UPDATE", "m2", "first, edited")),
        ],
        sleep=[rewrite(("first", ["m1"]), "second")],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))
    ids = [item.id for item in memory.items]
    assert len(ids) == len(set(ids)) == 3
    assert texts(memory) == ["first, edited", "second", "new"]


def test_empty_sleep_result_keeps_the_store() -> None:
    for reply in (rewrite(), rewrite("  ", "")):
        llm = ScriptedLLM(extract=[ops(("ADD", "", "keep me"))], sleep=[reply])
        memory = SelfEditMemory(llm, batch_size=1)
        memory.observe(ev(1))
        memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
        assert texts(memory) == ["keep me"]
        assert memory.failures["sleep"] == 1


def test_sleep_prompt_marks_what_changed_since_the_last_sleep() -> None:
    llm = ScriptedLLM(
        extract=[
            ops(("ADD", "", "old")),
            ops(("UPDATE", "m2", "first, edited"), ("ADD", "", "new")),
        ],
        sleep=[rewrite(("first", ["m1"]), "second")],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=1000)
    second_sleep = llm.calls[-1][2].splitlines()
    assert "- [m2] [new] first, edited" in second_sleep
    assert "- [m4] [new] new" in second_sleep
    assert "- [m3] second" in second_sleep


def test_sleep_is_skipped_when_nothing_changed() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", "", "habit"))], sleep=[rewrite(("habit", ["m1"]))])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    memory.observe(ev(2))  # extraction returns no operations
    memory.consolidate(T0 + timedelta(days=2), budget_tokens=1000)
    assert llm.tags() == ["selfedit_extract", "selfedit_sleep", "selfedit_extract"]


def test_sleep_output_room_grows_with_the_budget() -> None:
    for budget in (8_000, 30_000):
        llm = ScriptedLLM(extract=[ops(("ADD", "", "habit"))])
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
    llm = ScriptedLLM(extract=["not json", "still not", cut, cut, ops(("ADD", "", "ok"))])
    memory = SelfEditMemory(llm, batch_size=1)
    for i in (1, 2, 3):
        memory.observe(ev(i))
    assert memory.failures["extract"] == 2
    assert texts(memory) == ["ok"]


def test_an_unusable_reply_is_asked_for_once_more() -> None:
    echo = {"operations": {"type": "array", "items": {"type": "object"}}}
    llm = ScriptedLLM(extract=[echo, ops(("ADD", "", "second try"))])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    first, second = (prompt for _, _, prompt in llm.calls)
    assert second.startswith(first) and "Do not repeat the schema" in second
    assert "Do not repeat the schema" not in first
    assert texts(memory) == ["second try"]
    assert memory.failures["extract"] == 0 and memory.stats["extract_retries"] == 1


def test_operations_are_read_from_the_malformed_shapes_small_models_reply_with() -> None:
    one = '{"op": "ADD", "id": "", "text": "a"}'
    two = '{"op": "ADD", "id": "", "text": "b"}'
    wrapped = '{"type": "object", "properties": {"operations": [' + one + "]}"  # a brace short
    closed = '{"type": "object", "properties": {"operations": [' + two + ']}}, "required": []}'
    llm = ScriptedLLM(extract=[wrapped, closed, f"{one},\n {two}", one, f"[{two}]"])
    memory = SelfEditMemory(llm, batch_size=1)
    for i in range(5):
        memory.observe(ev(i))
    assert texts(memory) == ["a", "b", "a", "b", "a", "b"]
    assert memory.failures["extract"] == 0 and memory.stats["extract_retries"] == 0


def test_memories_keep_the_language_of_the_activity() -> None:
    # Most activity text is Chinese; English memories would only match on app names.
    llm = ScriptedLLM(extract=[ops(("ADD", "", "habit"))])
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    assert llm.tags() == ["selfedit_extract", "selfedit_sleep"]
    for system in llm.systems:
        assert "same language as the activity" in system
        assert "在WPS" in system  # a Chinese example, so the examples don't pull to English
    assert "do not translate" in llm.calls[1][2].lower()


# --- shared item model (memory/items.py), so C can score B's store ------------------------


def at(i: int) -> datetime:
    return ev(i).start


DAY2 = 25 * 60  # ev(DAY2) is on 2025-12-02


def test_items_are_shared_memory_items_stamped_with_event_times() -> None:
    llm = ScriptedLLM(extract=[ops(("ADD", "", "habit")), ops(("UPDATE", "m1", "habit, refined"))])
    memory = SelfEditMemory(llm, batch_size=2)
    memory.observe(ev(1))
    memory.observe(ev(2))
    item = memory.items[0]
    assert isinstance(item, MemoryItem)
    assert (item.id, item.created, item.last_supported) == ("m1", at(2), at(2))
    assert (item.support, item.days) == (1, ["2025-12-01"])
    memory.observe(ev(DAY2))
    memory.observe(ev(DAY2 + 1))
    assert item.text == "habit, refined"
    assert (item.created, item.last_supported) == (at(2), at(DAY2 + 1))
    assert (item.support, item.days) == (2, ["2025-12-01", "2025-12-02"])


def test_sleep_merge_carries_evidence_into_the_new_memory() -> None:
    llm = ScriptedLLM(
        extract=[
            ops(("ADD", "", "a")),
            ops(("UPDATE", "m1", "a, again")),
            ops(("ADD", "", "b")),
        ],
        sleep=[rewrite(("a and b", ["m1", "m2"]), ("brand new", ["m99"]))],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    for i in (1, 2, DAY2):
        memory.observe(ev(i))
    memory.items[0].importance = 0.9
    now = T0 + timedelta(days=3)
    memory.consolidate(now, budget_tokens=1000)
    merged, fresh = memory.items
    assert merged.id not in {"m1", "m2"} and merged.text == "a and b"
    assert (merged.created, merged.last_supported) == (at(1), at(DAY2))
    assert (merged.support, merged.days) == (3, ["2025-12-01", "2025-12-02"])
    assert merged.importance is None  # new text: C re-scores it
    # an unknown source id is ignored: the memory starts fresh at sleep time
    assert (fresh.created, fresh.last_supported, fresh.support) == (now, now, 1)
    assert fresh.days == ["2025-12-04"]


def test_sleep_keeps_an_unchanged_memory_as_is() -> None:
    llm = ScriptedLLM(
        extract=[ops(("ADD", "", "keep"), ("ADD", "", "x"), ("ADD", "", "y"))],
        sleep=[rewrite(("keep", ["m1"]), ("x and y", ["m2", "m3"]))],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    kept = memory.items[0]
    kept.importance, kept.recalls = 0.7, 4
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    assert memory.items[0] == kept  # same id, evidence and importance score


# --- recall --------------------------------------------------------------------------------


def test_recall_orders_by_the_relevance_scorer() -> None:
    class Fixed:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def scores(self, query: str, texts: list[str]) -> list[float]:
            self.queries.append(query)
            return [0.1, 0.9, 0.5]

    relevance = Fixed()
    memory = _stocked("a", "b", "c", relevance=relevance)
    text = memory.recall(ctx_for(ev(10, app="browser.exe", window="Long article")), 1000)
    assert text.splitlines() == ["- b", "- c", "- a"]
    assert all(w in relevance.queries[0] for w in ("browser.exe", "Long article", "step 10"))


def _stocked(*habits: str, **kwargs: Any) -> SelfEditMemory:
    llm = ScriptedLLM(extract=[ops(*[("ADD", "", h) for h in habits])])
    memory = SelfEditMemory(llm, batch_size=1, **kwargs)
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
        extract=[ops(("ADD", "", "after editing notes, asks chat.exe how to do things"))] * 20,
        sleep=[rewrite("after editing notes, asks chat.exe how to do things")],
    )
    memory = CONDITIONS["selfedit"]("p900", llm)
    assert memory.name == "selfedit"
    records = replay_user(log, samples, memory, llm, RunConfig())
    assert len(records) == len(samples)
    assert any(r.memory_tokens > 0 for r in records)
    decide_prompts = [p for tag, _, p in llm.calls if tag == "decide"]
    assert any("asks chat.exe how to do things" in p for p in decide_prompts)


def test_ids_stay_unique_when_a_rewrite_reuses_one_item_twice() -> None:
    llm = ScriptedLLM(
        extract=[ops(("ADD", "", "keep"))],
        sleep=[rewrite(("keep", ["m1"]), ("keep", ["m1"]))],
    )
    memory = SelfEditMemory(llm, batch_size=1)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(days=1), budget_tokens=1000)
    ids = [item.id for item in memory.items]
    assert len(ids) == len(set(ids))
    first, second = memory.items
    second.reinforce(T0 + timedelta(days=5))
    assert first.days == ["2025-12-01"]
