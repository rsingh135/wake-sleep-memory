from pathlib import Path

import pytest

from evaluation.report import format_report, summarize
from harness.runner import RunConfig, replay_user
from memory.base import NoMemory
from pab.label_intents import IntentLabel, label_samples
from pab.loader import load_user
from pab.samples import SampleConfig, build_user_samples
from tests.fakes import FakeLLM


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
