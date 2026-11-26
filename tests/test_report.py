from datetime import timedelta
from pathlib import Path

import pytest

from evaluation.report import (
    History,
    by_history,
    format_report,
    history_bucket,
    read_history,
    summarize,
)
from harness.agent import Decision
from harness.llm import Usage
from harness.runner import DecisionRecord, RunConfig, replay_user
from memory.base import NoMemory
from pab.label_intents import IntentLabel, label_samples
from pab.loader import load_user
from pab.samples import SampleConfig, build_user_samples, write_jsonl
from tests.factories import BASE, raw_event, write_user
from tests.fakes import FakeLLM, SpyMemory


def test_always_yes_agent_report(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    records = replay_user(log, samples, NoMemory(), FakeLLM(), RunConfig())
    labels = {
        s.sample_id: IntentLabel(
            sample_id=s.sample_id, intent="Coding & Programming", source="query"
        )
        for s in samples
        if s.need_help
    }
    rep = summarize(records, labels)
    assert rep.parse_failures == 0
    assert rep.timing.accuracy == pytest.approx(0.5)
    assert rep.timing.recall == 1.0
    assert rep.intent.accuracy == 1.0 and rep.intent.n == len(labels)
    assert rep.intent_query_only.n == len(labels)
    # FakeLLM answers with one fixed confidence, so it cannot rank moments at all.
    assert rep.auroc == pytest.approx(0.5)
    assert rep.missing_confidence == 0
    assert "condition none" in format_report(rep)

    strata = {s.sample_id: ("fresh" if s.need_help else "in-window") for s in samples}
    by = summarize(records, labels, strata).by_stratum
    assert by["fresh"].positives == by["fresh"].n == len(labels)
    assert by["in-window"].positives == 0 and by["in-window"].false_alarm_rate == 1.0
    assert "fresh" in format_report(summarize(records, labels, strata))


def test_parse_failures_are_counted_not_scored(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    samples = build_user_samples(log, SampleConfig())
    records = replay_user(log, samples, NoMemory(), FakeLLM("garbage"), RunConfig())
    rep = summarize(records, {})
    assert rep.parse_failures == len(samples) and rep.timing.n == 0


def test_label_samples_only_positives(two_day_user: Path) -> None:
    samples = build_user_samples(load_user(two_day_user), SampleConfig())
    labels = label_samples(FakeLLM({"intent": "翻译"}), samples)
    assert set(labels) == {s.sample_id for s in samples if s.need_help}
    assert {lab.intent for lab in labels.values()} == {"Translation"}
    assert {lab.source for lab in labels.values()} == {"query"}


def _record(sid: str, user: str, truth: bool, said: bool | None, conf: float) -> DecisionRecord:
    return DecisionRecord(
        sample_id=sid,
        user_id=user,
        condition="x",
        need_help_true=truth,
        query_true=None,
        decision=Decision(need_help=said, confidence=conf),
        memory_tokens=0,
        usage=Usage(),
        from_cache=True,
    )


def test_history_buckets() -> None:
    got = [history_bucket(d) for d in (0, 2, 3, 6, 7, 13, 14, 30)]
    assert got == ["<3d", "<3d", "3-7d", "3-7d", "7-14d", "7-14d", "14+d", "14+d"]


def _gappy_user(tmp_path: Path) -> Path:
    """Three active days (Dec 1, 4, 5); Dec 4 has a 6-hour midday gap, so an extra sleep."""
    user = "p910"
    events: list[dict] = []
    i = 1
    for start in (
        BASE,
        BASE + timedelta(days=3),
        BASE + timedelta(days=3, hours=6),
        BASE + timedelta(days=4),
    ):
        t = start
        for app, llm in [("editor.exe", False)] * 3 + [("chat.exe", True)] + [("web", False)] * 3:
            events.append(raw_event(user, i, t, 60, app=app, llm=llm))
            t += timedelta(seconds=70)
            i += 1
    return write_user(tmp_path / "志愿者910.json", user, events)


def test_read_history_counts_active_days_and_sleeps(tmp_path: Path) -> None:
    log = load_user(_gappy_user(tmp_path))
    samples = build_user_samples(log, SampleConfig(warmup_frac=0.0))
    write_jsonl(samples, tmp_path / "samples.jsonl")
    hist = read_history(tmp_path / "samples.jsonl", tmp_path)
    assert set(hist) == {s.sample_id for s in samples}

    by_day = {"2025-12-01": 0, "2025-12-04": 1, "2025-12-05": 2}  # calendar gaps don't count
    for s in samples:
        h = hist[s.sample_id]
        assert h.days == by_day[s.time.date().isoformat()]
        assert h.user_days == 3

    # Prior sleeps match what the runner actually does before each decision.
    spy = SpyMemory()
    replay_user(log, samples, spy, FakeLLM(), RunConfig())
    sleeps, seen = 0, []
    for kind, _ in spy.calls:
        sleeps += kind == "sleep"
        if kind == "recall":
            seen.append(sleeps)
    ordered = sorted(samples, key=lambda s: s.time)
    assert [hist[s.sample_id].sleeps for s in ordered] == seen
    assert sorted(set(seen)) == [0, 1, 2, 3]


def test_read_history_missing_inputs(tmp_path: Path) -> None:
    assert read_history(tmp_path / "nope.jsonl", tmp_path) == {}
    write_jsonl([], tmp_path / "samples.jsonl")
    assert read_history(tmp_path / "samples.jsonl", tmp_path / "no-data") == {}


def test_by_history_tables() -> None:
    records = [
        _record("a1", "short", True, True, 0.9),
        _record("a2", "short", False, True, 0.8),
        _record("b1", "long", True, True, 0.9),
        _record("b2", "long", False, False, 0.1),
        _record("b3", "long", True, False, 0.4),
        _record("b4", "long", False, None, 0.5),  # parse failure: not scored
        _record("c1", "long", True, True, 0.7),
    ]
    history = {
        "a1": History(days=1, sleeps=1, user_days=3),
        "a2": History(days=2, sleeps=3, user_days=3),
        "b1": History(days=15, sleeps=20, user_days=20),
        "b2": History(days=16, sleeps=22, user_days=20),
        "b3": History(days=4, sleeps=5, user_days=20),
        "b4": History(days=4, sleeps=5, user_days=20),
    }  # c1 has no history (not in the samples file)

    everyone = by_history(records, history)
    assert list(everyone) == ["<3d", "3-7d", "14+d", "unknown"]
    assert everyone["<3d"].n == 2 and everyone["<3d"].false_alarm_rate == 1.0
    assert everyone["<3d"].mean_sleeps == pytest.approx(2.0)
    assert everyone["3-7d"].n == 1 and everyone["3-7d"].accuracy == 0.0
    assert everyone["14+d"].accuracy == 1.0 and everyone["14+d"].auroc == 1.0
    assert everyone["14+d"].mean_sleeps == pytest.approx(21.0)
    assert everyone["unknown"].n == 1 and everyone["unknown"].mean_sleeps is None

    main = by_history(records, history, min_user_days=7)
    assert list(main) == ["3-7d", "14+d"]  # short user and unknown user dropped

    rep = summarize(records, {}, history=history)
    assert rep.by_history == everyone and rep.by_history_main == main
    text = format_report(rep)
    assert "users with >= 7 active days" in text and "all users" in text
    assert "14+d" in text
    assert "history" not in format_report(summarize(records, {}))
