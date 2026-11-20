from datetime import datetime, timedelta

from harness.runner import RunConfig, replay_user
from memory.base import DecisionContext, approx_tokens
from memory.baselines.kg import KGMemory, keywords
from memory.registry import CONDITIONS
from pab.loader import Event, Screen, UserLog
from pab.samples import SampleConfig, build_user_samples
from tests.fakes import FakeLLM

T0 = datetime(2025, 12, 1, 9, 0, 0)


def _ev(i: int, start: datetime, app: str, window: str = "", **kw) -> Event:
    return Event(
        event_id=f"p900_{i}",
        user_id="p900",
        index=i,
        start=start,
        end=start + timedelta(seconds=50),
        screens=[Screen(application=app, window=window)],
        is_llm=kw.pop("is_llm", False),
        **kw,
    )


def _history(days: int = 4) -> list[Event]:
    """Each day: a report in word.exe leads to a translation question, a news page to a summary
    question; the music player never leads to chatbot use."""
    hidden = {
        "responses": ["secretresponse text"],
        "conversation": "secretconversation text",
        "detailed_description": "secretdescription text",
    }
    steps = [
        (0, "word.exe", "quarterly report.docx", None),
        (1, "chat.exe", "assistant", "translate paragraph"),
        (10, "browser.exe", "news", None),
        (11, "chat.exe", "assistant", "summarize article"),
        (30, "music.exe", "playlist", None),
        (50, "music.exe", "playlist", None),
        (70, "music.exe", "playlist", None),
    ]
    events: list[Event] = []
    for d in range(days):
        for minute, app, window, query in steps:
            start = T0 + timedelta(days=d, minutes=minute)
            if query:
                secret = hidden if query.startswith("translate") else {}
                ev = _ev(len(events), start, app, window, is_llm=True, queries=[query], **secret)
            else:
                ev = _ev(len(events), start, app, window)
            events.append(ev)
    return events


def _fed(events: list[Event], memory: KGMemory | None = None) -> KGMemory:
    memory = memory or KGMemory()
    for e in events:
        memory.observe(e)
    return memory


def _ctx(*recent: Event, at: datetime | None = None) -> DecisionContext:
    t = at or (recent[-1].start + timedelta(seconds=55))
    return DecisionContext("p900", t, list(recent))


def test_kg_is_registered() -> None:
    memory = CONDITIONS["kg"]("p900", FakeLLM())
    assert memory.name == "kg"


def test_keywords_drop_extensions_and_noise() -> None:
    words = keywords("quarterly report.docx - Word")
    assert {"quarterly", "report"} <= words
    assert "docx" not in words
    assert keywords("实验报告") == {"实验", "验报", "报告"}  # CJK: character bigrams


def _line(text: str, needle: str) -> str:
    return next(line for line in text.splitlines() if needle in line)


def test_app_that_precedes_chatbot_use_is_a_strong_prior() -> None:
    memory = _fed(_history())
    later = T0 + timedelta(days=10)
    text = memory.recall(_ctx(_ev(99, later, "word.exe", "quarterly report.docx")), 2000)
    line = _line(text, "word.exe")
    assert "100% of 4" in line  # every word.exe moment was followed by a chatbot use
    assert "translate" in line  # intent comes from what the user typed back then
    assert "summarize" not in line  # ...after this context, not after others
    assert "assistant" not in line  # in every chat window: boilerplate, not intent
    for secret in ("secretresponse", "secretconversation", "secretdescription"):
        assert secret not in text  # never responses or pipeline text, only what was visible


def test_app_that_never_precedes_chatbot_use_shows_a_low_rate() -> None:
    memory = _fed(_history())
    text = memory.recall(_ctx(_ev(99, T0 + timedelta(days=10), "music.exe", "playlist")), 2000)
    line = _line(text, "music.exe")
    assert " 0% of 11" in line and "asked" not in line  # the last moment is still pending
    assert "playlist" not in text  # always seen with music.exe: same counts, shown once


def test_unseen_context_recalls_nothing() -> None:
    memory = _fed(_history())
    evening = T0 + timedelta(days=10, hours=12)  # no history at this hour either
    assert memory.recall(_ctx(_ev(99, evening, "game.exe", "boss")), 2000) == ""


def test_outcome_unknown_until_horizon_passes() -> None:
    """A moment counts only once a later event shows whether a chatbot use followed."""
    memory = KGMemory(min_count=1)
    first = _ev(0, T0, "word.exe", "draft")
    memory.observe(first)
    assert memory.recall(_ctx(first, at=T0 + timedelta(minutes=1)), 2000) == ""
    memory.observe(_ev(1, T0 + timedelta(minutes=2), "chat.exe", is_llm=True, queries=["x"]))
    probe = _ev(2, T0 + timedelta(days=1), "word.exe", "draft")
    assert "100% of 1" in _line(memory.recall(_ctx(probe), 2000), "word.exe")


def test_chatbot_after_horizon_does_not_count() -> None:
    memory = KGMemory(min_count=1, horizon=timedelta(minutes=5))
    memory.observe(_ev(0, T0, "word.exe"))
    memory.observe(_ev(1, T0 + timedelta(minutes=30), "chat.exe", is_llm=True, queries=["x"]))
    text = memory.recall(_ctx(_ev(2, T0 + timedelta(days=1), "word.exe")), 2000)
    assert " 0% of 1" in _line(text, "word.exe")


def test_min_count_hides_one_off_contexts() -> None:
    memory = KGMemory(min_count=3)
    memory.observe(_ev(0, T0, "word.exe"))
    memory.observe(_ev(1, T0 + timedelta(minutes=1), "chat.exe", is_llm=True, queries=["x"]))
    assert memory.recall(_ctx(_ev(2, T0 + timedelta(days=1), "word.exe")), 2000) == ""


def test_recall_respects_budget_and_is_deterministic() -> None:
    events = _history()
    probe = _ctx(_ev(99, T0 + timedelta(days=10), "word.exe", "quarterly report.docx"))
    a, b = _fed(events), _fed(events)
    assert a.recall(probe, 2000) == b.recall(probe, 2000)
    small = a.recall(probe, 40)
    assert approx_tokens(small) <= 40


def test_sleep_keeps_store_within_budget_and_keeps_strongest_evidence() -> None:
    memory = _fed(_history())
    full = memory.store_tokens
    memory.consolidate(T0 + timedelta(days=5), budget_tokens=full // 2)
    assert 0 < memory.store_tokens <= full // 2
    # the most-observed context (music.exe, three moments a day) survives; word.exe goes first
    text = memory.recall(_ctx(_ev(99, T0 + timedelta(days=10), "music.exe", "playlist")), 2000)
    assert "music.exe" in text
    text = memory.recall(_ctx(_ev(99, T0 + timedelta(days=10), "word.exe", "zzz")), 2000)
    assert "word.exe" not in text


def test_kg_in_replay() -> None:
    log = UserLog(user_id="p900", events=_history(days=6))
    samples = build_user_samples(log, SampleConfig())
    cfg = RunConfig()
    records = replay_user(log, samples, KGMemory(), FakeLLM(), cfg)
    assert records and all(r.condition == "kg" for r in records)
    assert all(r.memory_tokens <= cfg.recall_budget for r in records)
    assert any(r.memory_tokens > 0 for r in records)


def test_stats_say_whether_the_budget_bound() -> None:
    memory = _fed(_history())
    peak, keys = memory.store_tokens, len(memory._stats)
    memory.consolidate(T0 + timedelta(days=5), budget_tokens=peak)
    memory.consolidate(T0 + timedelta(days=6), budget_tokens=peak // 2)
    assert memory.stats["sleeps"] == 2
    assert memory.stats["sleeps_over_budget"] == 1
    assert memory.stats["items_cut"] == keys - len(memory._stats) > 0
    assert memory.stats["peak_store_tokens"] == peak


def test_sleep_keeps_the_intents_recall_would_show() -> None:
    # A long chat title is in every chat event, so its words have the highest raw counts.
    title = "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima"
    memory = KGMemory()
    for d in range(8):
        day = T0 + timedelta(days=d)
        for k, (app, query) in enumerate([("word.exe", "translate"), ("mail.exe", "summarize")]):
            at = day + timedelta(minutes=30 * k)
            memory.observe(_ev(0, at, app))
            chat = at + timedelta(minutes=1)
            memory.observe(_ev(1, chat, "chat.exe", title, is_llm=True, queries=[query]))
            again = chat + timedelta(seconds=55)
            memory.observe(_ev(2, again, "chat.exe", title, is_llm=True))
        memory.consolidate(day + timedelta(hours=12), budget_tokens=8000)
    text = memory.recall(_ctx(_ev(99, T0 + timedelta(days=20), "word.exe")), 2000)
    assert "translate" in _line(text, "word.exe")
    assert "alpha" not in text


def test_a_later_chat_is_not_credited_to_an_old_session() -> None:
    memory = KGMemory(min_count=1)
    memory.observe(_ev(0, T0, "word.exe"))
    memory.observe(
        _ev(1, T0 + timedelta(minutes=1), "chat.exe", is_llm=True, queries=["translate"])
    )
    memory.observe(_ev(2, T0 + timedelta(minutes=2), "chat.exe", is_llm=True, queries=["abstract"]))
    later = T0 + timedelta(days=2)
    memory.observe(_ev(3, later, "chat.exe", is_llm=True, queries=["flights"]))
    line = _line(memory.recall(_ctx(_ev(9, T0 + timedelta(days=3), "word.exe")), 2000), "word.exe")
    assert "abstract" in line  # the same session, seconds later
    assert "flights" not in line


def test_contexts_that_never_co_occur_are_both_shown() -> None:
    memory = KGMemory()
    for d in range(3):
        for k, app in enumerate(["alpha.exe", "beta.exe"]):
            at = T0 + timedelta(days=d, hours=k)
            memory.observe(_ev(0, at, app))
            chat = at + timedelta(minutes=1)
            memory.observe(_ev(1, chat, "chat.exe", is_llm=True, queries=["x"]))
    at = T0 + timedelta(days=9, hours=10)
    recent = [_ev(8, at, "alpha.exe"), _ev(9, at + timedelta(minutes=1), "beta.exe")]
    text = memory.recall(_ctx(*recent), 2000)
    assert "alpha.exe" in text and "beta.exe" in text


def test_recall_lists_the_strongest_departure_first_and_fits_a_tight_budget() -> None:
    memory = _fed(_history())
    at = T0 + timedelta(days=10)
    probe = _ctx(_ev(98, at, "music.exe"), _ev(99, at + timedelta(minutes=1), "word.exe"))
    text = memory.recall(probe, 2000)
    # 0 of 11 departs further from the overall rate than 4 of 4 once both are smoothed
    assert "overall 42%" in text
    assert text.index("music.exe") < text.index("word.exe")
    tight = memory.recall(probe, 150)
    assert len(tight.splitlines()) >= 2
    assert approx_tokens(tight) <= 150
    assert "09:00-12:00" in text  # the time-of-day prior


def test_the_ranking_is_by_strength_not_by_name() -> None:
    memory = KGMemory()
    for d in range(6):
        moments = [("alpha.exe", True), ("alpha.exe", False), ("zeta.exe", True)]
        for k, (app, asks) in enumerate(moments):
            at = T0 + timedelta(days=d, hours=k)
            memory.observe(_ev(0, at, app))
            if asks:
                chat = at + timedelta(minutes=1)
                memory.observe(_ev(1, chat, "chat.exe", is_llm=True, queries=["x"]))
    at = T0 + timedelta(days=9, hours=10)
    recent = [_ev(8, at, "alpha.exe"), _ev(9, at + timedelta(minutes=1), "zeta.exe")]
    text = memory.recall(_ctx(*recent), 2000)
    assert text.index("zeta.exe") < text.index("alpha.exe")
