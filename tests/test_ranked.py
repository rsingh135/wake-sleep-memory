"""Condition C (importance-ranked self-editing memory) with a scripted LLM, no network."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from memory.base import approx_tokens
from memory.importance import ImportanceConfig
from memory.ranked import RankedMemory
from memory.registry import CONDITIONS
from pab.loader import Event
from tests.test_selfedit import T0, ScriptedLLM, ctx_for, ev, ops, rewrite


class ImportanceLLM(ScriptedLLM):
    """ScriptedLLM that also answers importance calls from a text -> score (1..10) map."""

    def __init__(self, scores: dict[str, int], **kw: Any) -> None:
        super().__init__(**kw)
        self.scores = scores

    def complete(self, *, model: str, system: str, prompt: str, tag: str = "", **kw: Any):
        if tag != "importance":
            return super().complete(model=model, system=system, prompt=prompt, tag=tag, **kw)
        self.calls.append((tag, model, prompt))
        rows = []
        for line in prompt.splitlines():
            if line.startswith("["):
                item_id, text = line[1:].split("] ", 1)
                rows.append({"id": item_id, "score": self.scores.get(text, 1)})
        return (
            super()
            .complete(model=model, system=system, prompt=prompt, tag="_reply", **kw)
            .model_copy(update={"text": json.dumps({"scores": rows})})
        )


def _filled(llm: ImportanceLLM, memories: list[str], **kw: Any) -> RankedMemory:
    """A store holding ``memories`` after one wake batch and one sleep."""
    memory = RankedMemory(llm, batch_size=1, **kw)
    memory.observe(ev(1))
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=8000)
    assert [i.text for i in memory.items] == memories
    return memory


def test_sleep_scores_importance_once_per_item() -> None:
    llm = ImportanceLLM(
        {"asks AI to translate drafts": 9, "uses Excel": 2},
        extract=[ops(("ADD", "", "asks AI to translate drafts"), ("ADD", "", "uses Excel"))],
        sleep=[rewrite(("asks AI to translate drafts", ["m1"]), ("uses Excel", ["m2"]))],
    )
    memory = _filled(llm, ["asks AI to translate drafts", "uses Excel"])
    assert llm.tags().count("importance") == 1
    assert [round(i.importance, 3) for i in memory.items] == [round(8 / 9, 3), round(1 / 9, 3)]

    # A second sleep that keeps both items verbatim does not re-score them.
    memory.observe(ev(2))
    memory.consolidate(T0 + timedelta(hours=36), budget_tokens=8000)
    assert llm.tags().count("importance") == 1


def test_forgetting_evicts_low_value_items_not_the_tail() -> None:
    useful, noise = "asks AI to translate drafts", "opened a file once"
    llm = ImportanceLLM(
        {useful: 10, noise: 1},
        extract=[ops(("ADD", "", noise), ("ADD", "", useful))],
        sleep=[rewrite((noise, ["m1"]), (useful, ["m2"]))],
    )
    memory = RankedMemory(llm, batch_size=1)
    memory.observe(ev(1))
    budget = approx_tokens(f"- {useful}") + 1
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=budget)
    # B's tail-drop would keep the first item (the noise); C keeps the important one.
    assert [i.text for i in memory.items] == [useful]


def test_forget_only_ablation_and_b_drop_the_tail() -> None:
    useful, noise = "asks AI to translate drafts", "opened a file once"
    for name in ("selfedit", "importance-recall-only"):
        llm = ImportanceLLM(
            {useful: 10, noise: 1},
            extract=[ops(("ADD", "", noise), ("ADD", "", useful))],
            sleep=[rewrite((noise, ["m1"]), (useful, ["m2"]))],
        )
        memory = CONDITIONS[name]("u", llm)
        memory._batch_size = 1
        memory.observe(ev(1))
        memory.consolidate(T0 + timedelta(hours=12), budget_tokens=approx_tokens(f"- {noise}") + 1)
        assert [i.text for i in memory.items] == [noise], name


def test_recall_prefers_important_items_within_budget() -> None:
    a, b = "drafts in WPS then asks AI to polish", "drafts in WPS without help"
    llm = ImportanceLLM(
        {a: 10, b: 1},
        extract=[ops(("ADD", "", b), ("ADD", "", a))],
        sleep=[rewrite((b, ["m1"]), (a, ["m2"]))],
    )
    memory = _filled(llm, [b, a])
    ctx = ctx_for(ev(5, app="wps.exe", window="report.docx", summary="drafts in WPS"))
    out = memory.recall(ctx, budget_tokens=approx_tokens(f"- {a}") + 1)
    assert out == f"- {a}"
    assert [i.recalls for i in memory.items] == [0, 1]


def test_no_llm_ablation_never_calls_the_scorer() -> None:
    llm = ImportanceLLM(
        {},
        extract=[ops(("ADD", "", "asks AI to translate drafts"))],
        sleep=[rewrite(("asks AI to translate drafts", ["m1"]))],
    )
    memory = _filled(llm, ["asks AI to translate drafts"], config=ImportanceConfig(w_llm=0.0))
    assert "importance" not in llm.tags()
    assert memory.items[0].importance is None


def test_registry_names_match_module_names() -> None:
    llm = ImportanceLLM({})
    for name, factory in CONDITIONS.items():
        if name.startswith("importance"):
            assert factory("u", llm).name == name


def test_recall_never_drops_an_item_it_counted() -> None:
    # Each line costs one token more once rendered with its "- " prefix; the budget is counted
    # on the rendered line, so what is chosen is what is shown.
    a, b = "abcd", "efgh"
    llm = ImportanceLLM(
        {a: 9, b: 9},
        extract=[ops(("ADD", "", a), ("ADD", "", b))],
        sleep=[rewrite((a, ["m1"]), (b, ["m2"]))],
    )
    memory = _filled(llm, [a, b])
    ctx = ctx_for(ev(3))
    for budget in range(1, 10):
        before = [i.recalls for i in memory.items]
        shown = memory.recall(ctx, budget_tokens=budget).splitlines()
        counted = [i.line for i, n in zip(memory.items, before, strict=True) if i.recalls > n]
        assert sorted(shown) == sorted(counted)
        assert approx_tokens("\n".join(shown)) <= budget


def test_unscored_items_are_reported_as_a_failure() -> None:
    class SilentImportanceLLM(ImportanceLLM):
        def complete(self, *, tag: str = "", **kw: Any):
            reply = super().complete(tag=tag, **kw)
            if tag == "importance":
                return reply.model_copy(update={"text": '{"scores": []}'})
            return reply

    llm = SilentImportanceLLM(
        {},
        extract=[ops(("ADD", "", "asks AI to translate drafts"))],
        sleep=[rewrite(("asks AI to translate drafts", ["m1"]))],
    )
    memory = _filled(llm, ["asks AI to translate drafts"])
    assert memory.items[0].importance is None
    assert memory.failures["importance"] == 1


def _chat(i: int) -> Event:
    return ev(i).model_copy(update={"is_llm": True, "llm_platform": "ChatGPT"})


def _two_habits(**kw: Any) -> RankedMemory:
    a, b = "drafts in WPS then asks AI to polish", "drafts in WPS and asks AI to translate"
    llm = ImportanceLLM(
        {a: 5, b: 5},
        extract=[ops(("ADD", "", a), ("ADD", "", b))],
        sleep=[rewrite((a, ["m1"]), (b, ["m2"]))],
    )
    return _filled(llm, [a, b], **kw)


def test_a_recall_followed_by_a_chatbot_session_is_a_hit() -> None:
    memory = _two_habits()
    a, b = memory.items
    one = approx_tokens(a.line) + 1
    ctx = ctx_for(ev(10, app="wps.exe", summary="drafts in WPS then asks AI to polish"))
    assert memory.recall(ctx, budget_tokens=one) == a.line  # only a is shown
    memory.observe(ev(11))  # ordinary work inside the horizon decides nothing yet
    assert (a.recalls, a.hits) == (1, 0)
    memory.observe(_chat(12))
    assert (a.recalls, a.hits, a.last_hit) == (1, 1, _chat(12).start)
    assert (b.recalls, b.hits) == (0, 0)
    memory.observe(_chat(13))  # settled once: a later session adds nothing
    assert a.hits == 1


def test_a_recall_with_no_session_inside_the_horizon_is_not_a_hit() -> None:
    memory = _two_habits()
    a, _ = memory.items
    ctx = ctx_for(ev(10, app="wps.exe", summary="drafts in WPS then asks AI to polish"))
    memory.recall(ctx, budget_tokens=approx_tokens(a.line) + 1)
    memory.observe(_chat(10 + 6))  # ev(10) ends its window at +50s; 6 minutes later is too late
    assert (a.recalls, a.hits, a.last_hit) == (1, 0, None)
    # A session that started before the recall is not an outcome of it either.
    ctx = ctx_for(ev(30, app="wps.exe", summary="drafts in WPS then asks AI to polish"))
    memory.recall(ctx, budget_tokens=approx_tokens(a.line) + 1)
    memory.observe(_chat(29))
    assert a.hits == 0


def test_usage_moves_ranking_only_when_weighted() -> None:
    from memory.importance import importance, recency, usage

    memory = _two_habits()
    a, b = memory.items
    a.recalls, a.hits = 6, 6
    b.recalls, b.hits = 6, 0
    assert usage(a) == 7 / 8 and usage(b) == 1 / 8
    off, on = ImportanceConfig(), ImportanceConfig(w_usage=0.5)
    assert importance(a, off) == importance(b, off)
    assert importance(a, on) > importance(b, on)
    # A hit counts as fresh evidence for recency, but only with usage on.
    a.last_hit = a.last_supported + timedelta(days=7)
    now = a.last_hit
    assert recency(a, now, on) == 1.0 and recency(a, now, off) == 0.5

    assert CONDITIONS["importance-usage"]("u", memory._llm).config.w_usage == 0.5
    assert CONDITIONS["importance"]("u", memory._llm).config.w_usage == 0.0


def test_hits_survive_a_sleep_that_merges_items() -> None:
    memory = _two_habits()
    a, b = memory.items
    a.recalls, a.hits, a.last_hit = 3, 2, T0 + timedelta(hours=13)
    b.recalls, b.hits = 1, 1
    merged = "drafts in WPS then asks AI to polish or translate"
    memory._llm.queues["selfedit_extract"].append(ops(("ADD", "", "uses Excel")))
    memory._llm.queues["selfedit_sleep"].append(rewrite((merged, [a.id, b.id])))
    memory.observe(ev(40))
    memory.consolidate(T0 + timedelta(hours=36), budget_tokens=8000)
    (item,) = memory.items
    assert (item.text, item.recalls, item.hits) == (merged, 4, 3)
    assert item.last_hit == T0 + timedelta(hours=13)


def test_stats_say_whether_the_budget_ever_bound() -> None:
    from harness.run import format_memory_stats, memory_stats

    useful, noise = "asks AI to translate drafts", "opened a file once"

    def run(budget: int) -> RankedMemory:
        llm = ImportanceLLM(
            {useful: 10, noise: 1},
            extract=[ops(("ADD", "", noise), ("ADD", "", useful))],
            sleep=[rewrite((noise, ["m1"]), (useful, ["m2"]))],
        )
        memory = RankedMemory(llm, batch_size=1)
        memory.observe(ev(1))
        memory.consolidate(T0 + timedelta(hours=12), budget_tokens=budget)
        return memory

    loose, tight = run(8000), run(approx_tokens(f"- {useful}") + 1)
    assert (loose.stats["sleeps"], loose.stats["sleeps_over_budget"], loose.stats["items_cut"]) == (
        1,
        0,
        0,
    )
    assert (tight.stats["sleeps_over_budget"], tight.stats["items_cut"]) == (1, 1)
    stats = memory_stats({"u1": loose, "u2": tight, "u3": object()})
    assert sorted(stats) == ["u1", "u2"]
    line = format_memory_stats(stats, 400)
    assert "at 1 of 2 sleeps (1 of 2 users), 1 memories cut" in line
