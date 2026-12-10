"""The cache store: same wake for every policy, eviction policy the only thing that forgets."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from memory.cache import KEYS, POLICIES, CacheMemory, evict
from memory.items import MemoryItem, store_tokens
from memory.registry import CONDITIONS
from tests.test_ranked import ImportanceLLM
from tests.test_selfedit import T0, ctx_for, ev, ops

# Four notes of equal length, so a budget of three always evicts exactly one.
OLD, USED, FRESH, NOISE = "habit aaaa", "habit bbbb", "habit cccc", "habit dddd"
THREE = 3 * MemoryItem(id="x", text=OLD, created=T0, last_supported=T0).tokens


def _day(policy: str, scores: dict[str, int] | None = None, **kw: Any) -> CacheMemory:
    """One day that leaves a different victim for each policy.

    OLD was written first but recalled twice late in the day. USED was written second and
    reinforced once. FRESH and NOISE were written last; FRESH was recalled once, early.
    Oldest evicts OLD; least recently used evicts USED; least frequently used evicts NOISE.
    """
    llm = ImportanceLLM(
        scores or {},
        extract=[
            ops(("ADD", "", OLD)),
            ops(("ADD", "", USED)),
            ops(("UPDATE", "m2", USED)),
            ops(("ADD", "", FRESH), ("ADD", "", NOISE)),
        ],
    )
    memory = CacheMemory(llm, policy=policy, batch_size=1, **kw)
    for i in range(1, 5):
        memory.observe(ev(i))
    by_text = {item.text: item for item in memory.items}
    by_text[FRESH].recalled(T0 + timedelta(minutes=10))
    by_text[OLD].recalled(T0 + timedelta(minutes=20))
    by_text[OLD].recalled(T0 + timedelta(minutes=30))
    return memory


def _texts(memory: CacheMemory) -> list[str]:
    return [item.text for item in memory.items]


@pytest.mark.parametrize(
    ("policy", "victim"), [("oldest", OLD), ("lru", USED), ("lfu", NOISE), ("scored", NOISE)]
)
def test_each_policy_evicts_its_own_victim(policy: str, victim: str) -> None:
    # The rubric rates every note the same, so the scored policy is decided by recall alone.
    memory = _day(policy, {OLD: 5, USED: 5, FRESH: 5, NOISE: 5})
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
    assert set(_texts(memory)) == {OLD, USED, FRESH, NOISE} - {victim}
    assert memory.store_tokens <= THREE
    assert (memory.stats["sleeps_over_budget"], memory.stats["items_cut"]) == (1, 1)


def test_scored_policy_keeps_an_important_note_that_was_never_recalled() -> None:
    memory = _day("scored", {OLD: 2, USED: 2, FRESH: 2, NOISE: 10})
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
    assert NOISE in _texts(memory) and len(memory.items) == 3


def test_sleep_makes_no_rewrite_call_and_only_the_scored_policy_scores() -> None:
    for policy in POLICIES:
        memory = _day(policy)
        memory.consolidate(T0 + timedelta(hours=12), budget_tokens=THREE)
        tags = memory._llm.tags()
        assert "selfedit_sleep" not in tags
        assert ("importance" in tags) == (policy == "scored")


def test_nothing_is_evicted_while_the_store_fits() -> None:
    memory = _day("lru")
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=8000)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE]
    assert (memory.stats["sleeps_over_budget"], memory.stats["items_cut"]) == (0, 0)


def test_recall_is_relevance_only_and_feeds_the_next_eviction() -> None:
    # Same recalls under every policy; under LRU the recalled note outlives the others.
    memory = _day("lru")
    noise = next(i for i in memory.items if i.text == NOISE)
    ctx = ctx_for(ev(600, summary=NOISE))
    assert memory.recall(ctx, budget_tokens=noise.tokens) == noise.line
    assert (noise.recalls, noise.last_recalled) == (1, ctx.time)
    memory.consolidate(T0 + timedelta(hours=12), budget_tokens=noise.tokens)
    assert _texts(memory) == [NOISE]


def test_evict_stops_as_soon_as_the_store_fits_and_keeps_order() -> None:
    items = [
        MemoryItem(id=f"m{n}", text=text, created=T0 + timedelta(minutes=n), last_supported=T0)
        for n, text in enumerate([OLD, USED, FRESH, NOISE])
    ]
    kept, evicted = evict(items, THREE, KEYS["oldest"])
    assert [i.id for i in kept] == ["m1", "m2", "m3"] and [i.id for i in evicted] == ["m0"]
    kept, evicted = evict(items, 0, KEYS["oldest"])
    assert kept == [] and store_tokens(evicted) == store_tokens(items)


def test_registry_and_unknown_policy() -> None:
    llm = ImportanceLLM({})
    for name, factory in CONDITIONS.items():
        if name.startswith("evict-"):
            assert factory("u", llm).name == name
    assert CONDITIONS["evict-scored"]("u", llm).config.w_recall == 1.0
    assert CONDITIONS["evict-scored-no-recall"]("u", llm).config.w_recall == 0.0
    harness = CONDITIONS["evict-lru-archive-dense-record"]("u", llm)
    assert harness._archive and harness._quote_scope == "record"
    assert "activity" in harness._quotes_heading
    with pytest.raises(ValueError, match="unknown eviction policy"):
        CacheMemory(llm, policy="random")


# --- concurrent sleep: wake and a background sleep share the store ---------------------------

SLEEP_AT = T0 + timedelta(hours=1)
HALF_HOUR = timedelta(minutes=30)
LATE = "habit eeee"


def _sleeping(commit: str) -> CacheMemory:
    """LRU store whose sleep started at SLEEP_AT, chose to evict USED, and lands 30 min on."""
    memory = _day("lru", sleep_duration=HALF_HOUR, commit=commit)
    memory.consolidate(SLEEP_AT, budget_tokens=THREE)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE]  # nothing has landed yet
    return memory


def _minutes_after_sleep(memory: CacheMemory, minutes: int, summary: str = "") -> None:
    memory.observe(ev(60 + minutes, summary=summary))


@pytest.mark.parametrize("commit", ["overwrite", "validate", "invalidate"])
def test_an_undisturbed_sleep_lands_when_its_duration_has_passed(commit: str) -> None:
    memory = _sleeping(commit)
    _minutes_after_sleep(memory, 29)
    assert USED in _texts(memory)
    _minutes_after_sleep(memory, 30)
    assert _texts(memory) == [OLD, FRESH, NOISE]
    assert (memory.stats["items_cut"], memory.stats["lost_writes"]) == (1, 0)
    assert memory.stats["aborted_evictions"] == memory.stats["commits_over_budget"] == 0
    assert memory.stats["replans"] == 0


def _disturb(memory: CacheMemory) -> None:
    """During the sleep, wake recalls the note being evicted and writes a new one."""
    used = next(i for i in memory.items if i.text == USED)
    shown = memory.recall(ctx_for(ev(70, summary=USED)), budget_tokens=used.tokens)
    assert shown == used.line
    assert (memory.stats["reads_during_sleep"], memory.stats["stale_reads"]) == (1, 1)
    memory._llm.queues["selfedit_extract"].append(ops(("ADD", "", LATE), ("UPDATE", "m1", OLD)))
    _minutes_after_sleep(memory, 15)
    assert LATE in _texts(memory)


def test_overwrite_loses_what_wake_did_during_the_sleep() -> None:
    memory = _sleeping("overwrite")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    assert _texts(memory) == [OLD, FRESH, NOISE]  # the new note is gone, USED evicted anyway
    old = next(i for i in memory.items if i.text == OLD)
    assert old.version == 1  # wake's write to it was rolled back
    stats = memory.stats
    assert (stats["lost_writes"], stats["lost_recalls"], stats["evicted_in_use"]) == (2, 1, 1)
    assert stats["aborted_evictions"] == 0


def test_validate_keeps_wakes_writes_and_drops_the_stale_eviction() -> None:
    memory = _sleeping("validate")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    assert _texts(memory) == [OLD, USED, FRESH, NOISE, LATE]
    used = next(i for i in memory.items if i.text == USED)
    old = next(i for i in memory.items if i.text == OLD)
    assert (used.recalls, old.version) == (1, 2)
    stats = memory.stats
    assert (stats["aborted_evictions"], stats["items_cut"], stats["commits_over_budget"]) == (
        1,
        0,
        1,
    )
    assert stats["lost_writes"] == stats["lost_recalls"] == stats["evicted_in_use"] == 0
    # The next sleep sees the recall and the new note, and brings the store back under budget.
    memory.consolidate(SLEEP_AT + timedelta(hours=2), budget_tokens=THREE)
    _minutes_after_sleep(memory, 151)
    assert memory.store_tokens <= THREE and USED in _texts(memory)


def test_invalidate_plans_again_and_lands_within_budget_with_nothing_lost() -> None:
    memory = _sleeping("invalidate")
    _disturb(memory)
    _minutes_after_sleep(memory, 31)
    # Planned again on the live store: the recalled note and the new one stay, and the two
    # least recently used go instead.
    assert _texts(memory) == [OLD, USED, LATE]
    assert memory.store_tokens <= THREE
    stats = memory.stats
    assert (stats["replans"], stats["items_cut"], stats["commits_over_budget"]) == (1, 2, 0)
    assert stats["lost_writes"] == stats["lost_recalls"] == stats["evicted_in_use"] == 0
    assert stats["aborted_evictions"] == 0


def test_invalidate_replans_before_wakes_next_read() -> None:
    memory = _sleeping("invalidate")
    used = next(i for i in memory.items if i.text == USED)
    ctx = ctx_for(ev(70, summary=USED))
    memory.recall(ctx, budget_tokens=used.tokens)  # reads a note the plan evicts
    memory.recall(ctx, budget_tokens=used.tokens)  # the plan has caught up: no longer stale
    assert (memory.stats["stale_reads"], memory.stats["replans"]) == (1, 1)


def test_overwrite_brings_back_a_note_wake_deleted() -> None:
    memory = _sleeping("overwrite")
    memory._llm.queues["selfedit_extract"].append(ops(("DELETE", "m3", "")))
    _minutes_after_sleep(memory, 15)
    assert FRESH not in _texts(memory)
    _minutes_after_sleep(memory, 31)
    assert FRESH in _texts(memory) and memory.stats["lost_writes"] == 1


def test_a_new_sleep_first_lands_the_one_still_running() -> None:
    memory = _sleeping("validate")
    memory.consolidate(SLEEP_AT + timedelta(minutes=10), budget_tokens=THREE)
    assert USED not in _texts(memory) and memory.stats["sleeps"] == 2


def test_scored_sleep_scores_the_snapshot_and_validate_carries_the_scores_over() -> None:
    memory = _day("scored", {OLD: 9, USED: 9, FRESH: 9, NOISE: 9}, sleep_duration=HALF_HOUR)
    memory.consolidate(SLEEP_AT, budget_tokens=8000)
    assert all(item.importance is None for item in memory.items)  # not landed yet
    _minutes_after_sleep(memory, 31)
    assert [round(item.importance, 3) for item in memory.items] == [round(8 / 9, 3)] * 4


def test_concurrent_conditions_are_registered() -> None:
    llm = ImportanceLLM({})
    names = [n for n in CONDITIONS if "-concurrent-" in n]
    assert len(names) == 6
    for name in names:
        memory = CONDITIONS[name]("u", llm)
        assert memory.name == name and memory._sleep_duration == HALF_HOUR
    with pytest.raises(ValueError, match="unknown commit protocol"):
        CacheMemory(llm, policy="lru", commit="hope")


def test_trigger_conditions_use_the_trigger_purpose() -> None:
    from memory.registry import CONDITIONS
    from memory.selfedit import PURPOSES

    for name in ("selfedit-trigger", "evict-oldest-trigger", "evict-scored-trigger"):
        memory = CONDITIONS[name]("u", None)
        assert memory.name == name
        assert memory._purpose == PURPOSES["trigger"]
    assert CONDITIONS["selfedit"]("u", None)._purpose == PURPOSES["habit"]


def _chat_memory(**kw):
    """An archive store over three one-turn conversations; each turn becomes one note."""
    import json
    from dataclasses import dataclass
    from datetime import datetime, timedelta

    from harness.llm import Completion, Usage
    from memory.cache import CacheMemory

    @dataclass(frozen=True)
    class Turn:
        start: datetime
        text: str

        def render(self) -> str:
            return self.text

        @property
        def query_text(self) -> str:
            return self.text

    class NoteTaker:
        def complete(self, *, model, system, prompt, **_):
            new = prompt.split("## New activity (oldest first)\n")[1].split("\n\n## Task")[0]
            note = new.splitlines()[0].removeprefix("- ").split(".")[0]
            ops = {"operations": [{"op": "ADD", "id": "", "text": note}]}
            return Completion(text=json.dumps(ops), model=model, usage=Usage())

    budget = kw.pop("budget", 10**6)
    memory = CacheMemory(NoteTaker(), policy="oldest", purpose="chat", **kw)
    day = datetime(2023, 5, 1, 9)
    turns = [
        "The user bought a red kettle. It cost 40 dollars at the market on Elm Street.",
        "The user adopted a grey cat. The cat is called Miso and hates the vacuum cleaner.",
        "The user started pottery lessons. The teacher is Ana and the studio is by the river.",
    ]
    for k, text in enumerate(turns):
        at = day + timedelta(days=k)
        memory.observe(Turn(at, text))
        memory.consolidate(at + timedelta(hours=1), budget)
    return memory, day


def test_passages_split_long_text_and_keep_short_text_whole() -> None:
    from memory.cache import passages

    assert passages("One short line.") == ["One short line."]
    parts = passages("First sentence here. " * 40, limit=30)
    assert len(parts) > 3 and all(p.startswith("First sentence") for p in parts)
    assert passages("") == []


def test_archive_demotes_instead_of_deleting_and_promotes_on_recall() -> None:
    from datetime import timedelta

    from memory.base import DecisionContext

    memory, day = _chat_memory(archive=True, budget=12)
    # The store only fits the newest note; the two older ones were demoted, not lost.
    assert [i.text for i in memory.items] == ["The user started pottery lessons"]
    assert len(memory.archived) == 2 and memory.stats["demotions"] == 2

    ctx = DecisionContext("u", day + timedelta(days=9), [], query="What colour is the kettle?")
    out = memory.recall(ctx, 200)
    assert out.splitlines()[0] == "- The user bought a red kettle"
    assert memory.stats["promotions"] >= 1
    assert "The user bought a red kettle" in [i.text for i in memory.items]
    assert all(i.text != "The user bought a red kettle" for i in memory.archived)


def test_archive_recall_quotes_details_the_note_left_out() -> None:
    from datetime import timedelta

    from memory.base import DecisionContext, approx_tokens

    memory, day = _chat_memory(archive=True)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="How much did the kettle cost?")
    out = memory.recall(ctx, 120)
    assert "40 dollars" in out and "> " in out
    assert all("40 dollars" not in i.text for i in memory.items)  # only the raw record has it
    assert approx_tokens(out) <= 120
    # Too small a budget for any note: nothing, and no stray heading.
    assert memory.recall(ctx, 3) == ""


def test_without_archive_eviction_still_deletes_and_recall_is_notes_only() -> None:
    from datetime import timedelta

    from memory.base import DecisionContext

    memory, day = _chat_memory(budget=12)
    assert len(memory.items) == 1 and memory.archived == [] and memory.raw == {}
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="How much did the kettle cost?")
    assert "40 dollars" not in memory.recall(ctx, 200)


def test_passages_cut_a_long_unpunctuated_line_between_words() -> None:
    from memory.base import approx_tokens
    from memory.cache import passages

    parts = passages("alpha, beta, gamma, delta " * 100, limit=30)
    assert len(parts) > 10 and all(approx_tokens(p) <= 30 for p in parts)
    assert " ".join(parts) == ("alpha, beta, gamma, delta " * 100).strip()


def test_a_quote_from_the_middle_of_a_turn_says_when_and_who() -> None:
    import json
    from datetime import datetime, timedelta

    from harness.llm import Completion, Usage
    from longmemeval.conditions import ChatTurn
    from memory.base import DecisionContext
    from memory.cache import CacheMemory

    class NoteTaker:
        def complete(self, *, model, **_):
            ops = {"operations": [{"op": "ADD", "id": "", "text": "Talked about a trip to Lisbon"}]}
            return Completion(text=json.dumps(ops), model=model, usage=Usage())

    filler = "We compared a great many ordinary hotels near the old town. " * 12
    content = (
        "Here is the Lisbon trip plan. "
        + filler
        + "The Lisbon tram ticket costs 3 euros. "
        + filler
        + "The Lisbon trip ends at the Belem tower."
    )
    at = datetime(2023, 5, 1, 9)
    memory = CacheMemory(NoteTaker(), policy="oldest", purpose="chat", archive=True)
    memory.observe(ChatTurn(at, "assistant", content))
    memory.consolidate(at + timedelta(hours=1), 10**6)

    ctx = DecisionContext("u", at + timedelta(days=9), [], query="Lisbon trip tram ticket tower")
    quotes = [line for line in memory.recall(ctx, 400).splitlines() if line.startswith("> ")]
    tram = next(q for q in quotes if "3 euros" in q)
    assert tram.startswith("> 2023-05-01 09:00 | assistant: … ")
    # Pieces of one turn come out in the order they were said, whatever their rank.
    said = [k for q in quotes for k, mark in enumerate(("plan", "3 euros", "Belem")) if mark in q]
    assert said == [0, 1, 2]
    assert quotes[0].startswith("> 2023-05-01 09:00 | assistant: Here is the Lisbon trip plan.")


def test_overwrite_does_not_drop_a_promoted_note_from_both_levels() -> None:
    from datetime import timedelta

    from memory.base import DecisionContext

    memory, day = _chat_memory(
        archive=True, budget=12, sleep_duration=timedelta(hours=2), commit="overwrite"
    )
    assert [i.text for i in memory.archived] == ["The user bought a red kettle"]
    # The last sleep is still running; a recall promotes the kettle note into the store.
    during = day + timedelta(days=2, hours=1, minutes=30)
    memory.recall(DecisionContext("u", during, [], query="What colour is the kettle?"), 200)
    assert "The user bought a red kettle" in [i.text for i in memory.items]

    memory._land(day + timedelta(days=9))
    assert [i.text for i in memory.items] == ["The user started pottery lessons"]
    assert sorted(i.text for i in memory.archived) == [
        "The user adopted a grey cat",
        "The user bought a red kettle",
    ]


def test_recall_can_quote_from_the_whole_record_not_only_behind_the_notes_shown() -> None:
    from datetime import timedelta

    import pytest

    from memory.base import DecisionContext, approx_tokens

    ask = "How much did the kettle cost?"
    # No budget share for notes before quotes: nothing is shown yet, so the default scope
    # (the conversations behind the notes shown) has nothing to quote from.
    memory, day = _chat_memory(archive=True, note_share=0.0)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query=ask)
    assert "40 dollars" not in memory.recall(ctx, 120)

    memory, _ = _chat_memory(archive=True, note_share=0.0, quote_scope="record")
    out = memory.recall(ctx, 120)
    assert "40 dollars" in out and approx_tokens(out) <= 120
    assert any(
        p.text.startswith("It cost 40") or "40 dollars" in p.text for p in memory.last_quoted
    )

    with pytest.raises(ValueError, match="quote scope"):
        _chat_memory(archive=True, quote_scope="everything")


def test_notes_can_be_shown_oldest_first_with_their_dates_within_the_budget() -> None:
    from datetime import timedelta

    from memory.base import DecisionContext, approx_tokens

    memory, day = _chat_memory(archive=True, dated=True)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="pottery lessons, cat, kettle")
    out = memory.recall(ctx, 200)
    notes = [line for line in out.splitlines() if line.startswith("- ")]
    assert notes == [
        "- [2023-05-01] The user bought a red kettle",
        "- [2023-05-02] The user adopted a grey cat",
        "- [2023-05-03] The user started pottery lessons",
    ]
    # The date is part of what the budget pays for.
    for budget in (8, 14, 30):
        assert approx_tokens(memory.recall(ctx, budget)) <= budget


def test_the_best_notes_can_widen_the_search_of_the_raw_record() -> None:
    from datetime import datetime

    from memory.cache import Passage, most_relevant
    from memory.relevance import LexicalRelevance

    day = datetime(2023, 5, 1, 9)
    kettle = Passage(day, 0, "t", "It cost 40 dollars at the market on Elm Street.")
    cat = Passage(day, 1, "t", "Miso hates the vacuum cleaner.")
    ask, note = "Which pet did I adopt?", "The grey cat is called Miso and hates the vacuum"
    rel = LexicalRelevance()
    alone = most_relevant(rel, ask, [kettle, cat], 1000)
    widened = most_relevant(rel, ask, [kettle, cat], 1000, also=[note])
    # The question alone does not reach the cat's passage at all; the note that matched
    # the question does, and puts that passage first.
    assert alone == [kettle]
    assert widened[0] is cat and len(widened) == 2
    assert most_relevant(rel, ask, [], 1000, also=[note]) == []


def test_further_searches_take_turns_with_the_question() -> None:
    from datetime import datetime

    from memory.base import approx_tokens
    from memory.cache import Passage, most_relevant
    from memory.relevance import LexicalRelevance

    at = datetime(2023, 5, 1, 9)
    kettle = Passage(at, 0, "", "The red kettle cost 40 dollars at the market.")
    kettles = Passage(at, 1, "", "The red kettle from the market whistles.")
    cat = Passage(at, 2, "", "Miso the grey cat hates the vacuum cleaner.")
    rel, ask = LexicalRelevance(), "What did the red kettle from the market cost?"
    room = 2 * max(approx_tokens(p.quote) + 1 for p in (kettle, kettles, cat))
    alone = most_relevant(rel, ask, [kettle, kettles, cat], room)
    assert cat not in alone and len(alone) == 2
    # The second search gets the second pick, ahead of the question's second-best passage.
    both = most_relevant(rel, ask, [kettle, kettles, cat], room, searches=["grey cat Miso"])
    assert both[1] is cat and len(both) == 2
    # A search that matches nothing takes no turn and costs nothing.
    assert most_relevant(rel, ask, [kettle, kettles, cat], room, searches=["zzzz"]) == alone


def test_search_replies_are_read_one_query_per_line() -> None:
    from memory.cache import _searches

    assert _searches("NONE", 2) == [] and _searches(" none.\n", 2) == []
    assert _searches('1. kettle price\n- "cat name"\n* third', 2) == ["kettle price", "cat name"]
    assert _searches("kettle\n\nkettle\n", 2) == ["kettle"]


def test_search_again_finds_what_the_question_alone_missed() -> None:
    from datetime import timedelta

    from harness.llm import Completion, Usage
    from memory.base import DecisionContext, approx_tokens

    asked: list[str] = []

    def reply(text: str):
        def complete(*, model, prompt, tag, **_):
            asked.append(prompt)
            assert tag == "recall_search"
            return Completion(text=text, model=model, usage=Usage())

        return complete

    question = "What does the pottery teacher's studio look out on, and what did the kettle cost?"
    kw = {"archive": True, "quote_scope": "record", "note_share": 0.25}
    budget = 70  # room for two quotes: the question alone spends the second on the cat

    memory, day = _chat_memory(**kw)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query=question)
    plain = memory.recall(ctx, budget)
    assert "by the river" in plain and "40 dollars" not in plain

    memory, day = _chat_memory(**kw, search_again=2)
    memory._llm.complete = reply("red kettle cost dollars market")
    out = memory.recall(ctx, budget)
    assert "by the river" in out and "40 dollars" in out and approx_tokens(out) <= budget
    assert question in asked[0] and "by the river" in asked[0]  # it saw the first search
    assert memory.stats["further_searches"] == 1
    assert [p.text for p in memory.last_quoted if "40 dollars" in p.text]

    # Nothing missing: the recall is the plain one, for one more call.
    memory, day = _chat_memory(**kw, search_again=2)
    memory._llm.complete = reply("NONE")
    assert memory.recall(ctx, budget) == plain and memory.stats["further_searches"] == 0

    # A cut-off reply is counted and the first search stands.
    memory, day = _chat_memory(**kw, search_again=2)
    memory._llm.complete = lambda *, model, **_: Completion(
        text="red kettle cost", model=model, usage=Usage(), stop_reason="max_tokens"
    )
    assert memory.recall(ctx, budget) == plain and memory.failures["search"] == 1


def test_keyword_relevance_ranks_by_the_rare_words_of_the_query() -> None:
    from memory.relevance import KeywordRelevance

    texts = [
        "The tram ticket in Lisbon costs 3 euros.",
        "The hotel in Lisbon is near the old town.",
        "The hotel in Porto is near the river.",
    ]
    rel = KeywordRelevance()
    tram, hotel, porto = rel.scores("Lisbon tram ticket", texts)
    assert tram > hotel > porto == 0.0 and tram <= 1.0
    assert rel.scores("zzzz", texts) == [0.0, 0.0, 0.0] and rel.scores("tram", []) == []
    assert rel.scores_many(["tram", "Porto"], texts)[1][2] > 0


def test_further_searches_can_be_ranked_by_keyword() -> None:
    from datetime import datetime

    from memory.cache import Passage, most_relevant
    from memory.relevance import KeywordRelevance, LexicalRelevance

    class Never:
        def scores(self, query, texts):
            assert query == "question", "the further search is not ranked by this measure"
            return [0.0 for _ in texts]

    at = datetime(2023, 5, 1, 9)
    kettle = Passage(at, 0, "", "The red kettle cost 40 dollars at the market.")
    cat = Passage(at, 1, "", "Miso the grey cat hates the vacuum cleaner.")
    found = most_relevant(
        Never(),
        "question",
        [kettle, cat],
        1000,
        searches=["Miso"],
        search_relevance=KeywordRelevance(),
    )
    assert found == [cat]
    assert most_relevant(LexicalRelevance(), "kettle", [kettle, cat], 1000)[0] is kettle


def test_quotes_that_cost_less_than_their_text_fit_more_in_the_same_budget() -> None:
    from datetime import timedelta

    import pytest

    from memory.base import DecisionContext, approx_tokens

    kw = {"archive": True, "note_share": 0.0, "quote_scope": "record"}
    memory, day = _chat_memory(**kw)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="How much did the kettle cost?")
    as_text = memory.recall(ctx, 40)
    assert len(memory.last_quoted) == 1 and approx_tokens(as_text) <= 40

    # At half the cost the same budget holds twice the quotes: more text than the budget,
    # because the quotes are not going to be sent as text.
    memory, _ = _chat_memory(**kw, quote_cost=0.5)
    cheaper = memory.recall(ctx, 40)
    assert len(memory.last_quoted) == 2 and approx_tokens(cheaper) > 40
    heading = approx_tokens(memory._quotes_heading) + 1
    quotes = sum(approx_tokens(p.quote) + 1 for p in memory.last_quoted)
    assert heading + quotes * 0.5 <= 40

    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match="quote_cost"):
            _chat_memory(archive=True, quote_cost=bad)


def test_the_best_quotes_stay_at_full_cost_and_the_rest_come_under_their_own_heading() -> None:
    from datetime import timedelta

    import pytest

    from memory.base import DecisionContext, approx_tokens
    from memory.cache import MORE_QUOTES_HEADING, full_cost, most_relevant

    kw = {"archive": True, "note_share": 0.0, "quote_scope": "record"}
    memory, day = _chat_memory(**kw, quote_cost=0.5, full_quote_share=0.5)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="How much did the kettle cost?")
    budget = 90
    found = memory.recall(ctx, budget)
    cheap = memory.last_cheap
    full = [p for p in memory.last_quoted if p not in cheap]
    assert full and cheap and memory.last_quoted == full + cheap  # best first, then the rest
    text, more = found.split("\n" + MORE_QUOTES_HEADING + "\n")
    assert all(p.quote in text for p in full) and all(p.quote in more for p in cheap)
    assert not any(p.quote in text for p in cheap)

    def tokens(quotes: list) -> int:
        return sum(approx_tokens(p.quote) + 1 for p in quotes)

    headings = approx_tokens(memory._quotes_heading) + approx_tokens(MORE_QUOTES_HEADING) + 2
    room = budget - headings
    assert tokens(full) <= room * 0.5
    assert headings + tokens(full) + tokens(cheap) * 0.5 <= budget
    # The same passages a search at the two costs picks, and the same count at full cost.
    candidates = [p for b in sorted(memory.raw) for p in memory.raw[b]]
    again = most_relevant(
        memory._relevance, ctx.query_text, candidates, room, full_tokens=room // 2, rest_cost=0.5
    )
    assert again == memory.last_quoted and full_cost(again, room // 2) == len(full)

    with pytest.raises(ValueError, match="full_quote_share"):
        _chat_memory(archive=True, full_quote_share=0.5)
    with pytest.raises(ValueError, match="full_quote_share"):
        _chat_memory(archive=True, quote_cost=0.5, full_quote_share=1.0)


def _long_passages():
    from datetime import datetime, timedelta

    from memory.cache import Passage

    day = datetime(2023, 5, 1, 9)
    filler = "We talked about the weather."
    facts = [
        "The red kettle cost 40 dollars at the market.",
        "The blue kettle cost 25 dollars online.",
        "The green kettle cost 60 dollars at the mall.",
        "The steel kettle cost 80 dollars at the fair.",
    ]
    return [
        Passage(day + timedelta(days=k), 0, f"day {k}", f"day {k}: {filler} {fact} {filler}")
        for k, fact in enumerate(facts)
    ]


def test_an_excerpt_is_the_sentences_of_a_passage_that_say_most_about_the_question() -> None:
    from memory.base import approx_tokens
    from memory.cache import CUT, Passage, excerpt
    from memory.relevance import LexicalRelevance

    rel = LexicalRelevance()
    passage = _long_passages()[0]
    short = excerpt(rel, "How much did the red kettle cost?", passage, 15)
    assert "red kettle cost 40 dollars" in short.text and "weather" not in short.text
    assert short.text.endswith(CUT) and approx_tokens(short.text) <= 15 + approx_tokens(CUT)
    # It starts inside the piece, so its quote says again when it was said.
    assert short.inner and short.quote.startswith("> day 0: … The red kettle")
    assert (short.start, short.index, short.label) == (passage.start, 0, passage.label)
    # The opening sentence keeps the label it already starts with.
    turn = Passage(passage.start, 0, "t", "t: The kettle is red. Miso hates the vacuum. Ana pots.")
    opening = excerpt(rel, "Which kettle is red?", turn, 8)
    assert not opening.inner and opening.quote == "> t: The kettle is red. …"
    # Sentences next to the best one come along while they fit; a passage that fits is kept.
    wider = excerpt(rel, "How much did the red kettle cost?", passage, 22)
    assert (
        wider.text == "The red kettle cost 40 dollars at the market. We talked about the weather."
    )
    small = Passage(passage.start, 0, "t", "The kettle cost 40 dollars.")
    assert excerpt(rel, "kettle", small, 15) is small


def test_quotes_after_the_best_are_cut_to_excerpts_so_more_of_them_fit() -> None:
    from memory.base import approx_tokens
    from memory.cache import excerpt, most_relevant
    from memory.relevance import LexicalRelevance

    rel = LexicalRelevance()
    ask = "How much did each kettle cost?"
    candidates = _long_passages()
    whole = approx_tokens(candidates[0].quote) + 1
    room = whole * 3
    plain = most_relevant(rel, ask, candidates, room)
    assert len(plain) == 3

    def shorter(p):
        return excerpt(rel, ask, p, 15)

    mixed = most_relevant(rel, ask, candidates, room, full_tokens=whole, shorter=shorter)
    assert len(mixed) == 4 and mixed[0] in candidates  # the best one whole
    assert all(p not in candidates and "kettle cost" in p.text for p in mixed[1:])
    assert sum(approx_tokens(p.quote) + 1 for p in mixed) <= room


def test_recall_shows_excerpts_under_their_own_heading_within_the_budget() -> None:
    from datetime import timedelta

    import pytest

    from memory.base import DecisionContext, approx_tokens
    from memory.cache import EXCERPTS_HEADING

    kw = {"archive": True, "note_share": 0.0, "quote_scope": "record"}
    memory, day = _chat_memory(**kw, full_quote_share=0.5, excerpt_tokens=8)
    ctx = DecisionContext("u", day + timedelta(days=9), [], query="How much did the kettle cost?")
    budget = 80
    found = memory.recall(ctx, budget)
    cheap = memory.last_cheap
    full = [p for p in memory.last_quoted if p not in cheap]
    assert full and cheap
    text, more = found.split("\n" + EXCERPTS_HEADING + "\n")
    assert all(p.quote in text for p in full) and all(p.quote in more.splitlines() for p in cheap)
    assert approx_tokens(found) <= budget
    raw = [p for b in memory.raw for p in memory.raw[b]]
    assert all(p in raw for p in full) and all(p not in raw for p in cheap)

    with pytest.raises(ValueError, match="excerpt_tokens"):
        _chat_memory(archive=True, excerpt_tokens=8)
    with pytest.raises(ValueError, match="excerpt_tokens"):
        _chat_memory(archive=True, quote_cost=0.5, full_quote_share=0.5, excerpt_tokens=8)
