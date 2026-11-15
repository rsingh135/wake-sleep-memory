import json
from datetime import datetime, timedelta

import pytest

from memory.importance import (
    ImportanceConfig,
    behavior,
    forget,
    importance,
    parse_importance,
    rank_for_recall,
    recency,
    score_importance,
    value,
)
from memory.items import MemoryItem, store_tokens
from memory.relevance import LexicalRelevance
from tests.fakes import FakeLLM

NOW = datetime(2025, 12, 20, 12)
CFG = ImportanceConfig()


def item(
    i: str,
    text: str = "note",
    *,
    age_days: float = 0,
    days: int = 1,
    support: int = 1,
    imp: float | None = None,
) -> MemoryItem:
    seen = NOW - timedelta(days=age_days)
    return MemoryItem(
        id=i,
        text=text,
        created=seen,
        last_supported=seen,
        support=support,
        days=[f"2025-12-{d + 1:02d}" for d in range(days)],
        importance=imp,
    )


def test_recency_halves_every_half_life() -> None:
    assert recency(item("a"), NOW, CFG) == 1.0
    assert recency(item("a", age_days=7), NOW, CFG) == pytest.approx(0.5)
    assert recency(item("a", age_days=14), NOW, CFG) == pytest.approx(0.25)


def test_behavior_rewards_distinct_days_over_repeats() -> None:
    five_days = item("a", days=5, support=5)
    one_day_five_times = item("b", days=1, support=5)
    assert behavior(five_days, CFG) > behavior(one_day_five_times, CFG) > behavior(item("c"), CFG)


def test_importance_uses_behavior_until_llm_scores() -> None:
    it = item("a", days=3, support=3)
    assert importance(it, CFG) == pytest.approx(behavior(it, CFG))
    it.importance = 1.0
    assert importance(it, CFG) == pytest.approx(0.6 * 1.0 + 0.4 * behavior(it, CFG))
    llm_only = ImportanceConfig(w_behavior=0)
    assert importance(it, llm_only) == 1.0


def test_reinforce_tracks_days_and_support() -> None:
    it = item("a")
    it.reinforce(NOW + timedelta(hours=1))
    it.reinforce(datetime(2025, 12, 21, 9))
    assert it.support == 3 and it.days[-1] == "2025-12-21"
    assert it.last_supported == datetime(2025, 12, 21, 9)


def test_forget_evicts_lowest_value_per_token_until_it_fits() -> None:
    useful = item("useful", "x" * 40, days=5, support=8, imp=1.0)
    stale = item("stale", "y" * 40, age_days=30, imp=0.1)
    long_meh = item("long", "z" * 400, imp=0.4)
    budget = useful.tokens + stale.tokens
    kept, evicted = forget([useful, stale, long_meh], budget, NOW, CFG)
    # The month-old note has the lowest value per token and is evicted first, but once the
    # long note is gone too it fits again, so it is restored.
    assert [i.id for i in evicted] == ["long"]
    assert store_tokens(kept) <= budget
    kept, evicted = forget([useful, stale, long_meh], useful.tokens, NOW, CFG)
    assert [i.id for i in kept] == ["useful"]


def test_forget_is_a_no_op_under_budget() -> None:
    items = [item("a"), item("b")]
    assert forget(items, 10_000, NOW, CFG) == (items, [])


def test_recall_prefers_relevant_important_items_within_budget() -> None:
    items = [
        item("wps", "drafting reports in WPS, asks AI to polish wording", imp=0.9, days=4),
        item("game", "plays a card game at lunch", imp=0.1),
        item("code", "debugging Python in VS Code, pastes errors into a chatbot", imp=0.9),
    ]
    chosen = rank_for_recall(
        items, "WPS report draft", LexicalRelevance(), NOW, budget_tokens=1000, cfg=CFG
    )
    assert chosen[0].id == "wps" and chosen[-1].id == "game"
    tight = rank_for_recall(
        items, "WPS report draft", LexicalRelevance(), NOW, budget_tokens=items[0].tokens, cfg=CFG
    )
    assert [i.id for i in tight] == ["wps"]


def test_value_never_zero() -> None:
    assert value(item("a", age_days=365, imp=0.0), NOW, CFG) > 0


def test_lexical_relevance_handles_chinese() -> None:
    rel = LexicalRelevance().scores("翻译论文", ["用AI翻译英文论文", "打游戏"])
    assert rel[0] > rel[1] == 0.0


def test_parse_importance_maps_and_validates() -> None:
    text = json.dumps(
        {"scores": [{"id": "a", "score": 10}, {"id": "b", "score": 1}, {"id": "zz", "score": 5}]}
    )
    assert parse_importance(text, {"a", "b"}) == {"a": 1.0, "b": 0.0}
    assert parse_importance("nope", {"a"}) == {}
    assert parse_importance('{"scores": [{"id": "a", "score": 99}]}', {"a"}) == {"a": 1.0}


def test_score_importance_batches_and_skips_scored() -> None:
    items = [item(f"i{n}") for n in range(5)] + [item("done", imp=0.3)]
    llm = FakeLLM({"scores": [{"id": f"i{n}", "score": 4} for n in range(5)]})
    assert score_importance(llm, items, batch_size=2) == 5
    assert len(llm.prompts) == 3  # 5 unscored items in batches of 2
    assert all(i.importance == pytest.approx(1 / 3) for i in items[:5])
    assert items[-1].importance == 0.3
    assert "[done]" not in "".join(llm.prompts)
