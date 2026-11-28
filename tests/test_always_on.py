"""The always-on stream and its interruption-budget scoring, on synthetic data."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from evaluation.always_on import Tick, average_precision, evaluate, fit_threshold, speak
from pab.always_on import build_user_ticks
from pab.loader import load_user
from pab.samples import SampleConfig, build_user_samples, candidates

T0 = datetime(2025, 12, 1, 9, 0, 0)


def tick(minute: float, score: float, onset: bool = False, user: str = "u", day: int = 0) -> Tick:
    return Tick(user, T0 + timedelta(days=day, minutes=minute), score, onset)


def test_stream_has_every_scored_moment_and_the_same_positives(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    cfg = SampleConfig()
    ticks = build_user_ticks(log, cfg)
    positives, pool = candidates(log, cfg)
    assert all(s.split == "eval" for s in ticks)
    assert [s.time for s in ticks] == sorted(s.time for s in ticks)
    assert len(ticks) == sum(s.split == "eval" for s in positives + pool)
    sampled = {s.sample_id for s in build_user_samples(log, cfg) if s.split == "eval"}
    assert sampled <= {s.sample_id for s in ticks}  # the balanced set is a subset of the stream
    assert sum(s.need_help for s in ticks) < len(ticks) / 2  # the real mix, not half and half


def test_spacing_thins_negatives_but_never_drops_an_onset(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    cfg = SampleConfig()
    full = build_user_ticks(log, cfg)
    thin = build_user_ticks(log, cfg, timedelta(minutes=3))
    assert len(thin) < len(full)
    assert [s for s in thin if s.need_help] == [s for s in full if s.need_help]
    negatives = [s.time for s in thin if not s.need_help]
    gaps = [b - a for a, b in zip(negatives, negatives[1:], strict=False)]
    assert all(g >= timedelta(minutes=3) for g in gaps)


def test_the_agent_stays_silent_during_its_cooldown() -> None:
    ticks = [tick(0, 0.9), tick(5, 0.9), tick(10, 0.9), tick(11, 0.2), tick(25, 0.9)]
    spoken = speak(ticks, 0.5, timedelta(minutes=10))
    assert [t.time.minute for t in spoken] == [0, 10, 25]


def test_threshold_is_the_lowest_that_stays_within_budget() -> None:
    day = {"u": [tick(0, 0.9), tick(20, 0.6), tick(40, 0.6), tick(60, 0.3)]}
    cooldown = timedelta(minutes=10)
    assert fit_threshold(day, 4, cooldown) == 0.3
    assert fit_threshold(day, 3, cooldown) == 0.6
    assert fit_threshold(day, 1, cooldown) == 0.9
    assert fit_threshold(day, 0, cooldown) == float("inf")


def test_budget_scores_credit_an_alert_shortly_before_the_onset() -> None:
    # Two users with the same day: a confident alert one minute before the onset, a confident
    # false alarm, and low scores elsewhere. Each user's threshold comes from the other.
    def day(user: str) -> list[Tick]:
        return [
            tick(0, 0.2, user=user),
            tick(29, 0.9, user=user),
            tick(30, 0.1, onset=True, user=user),
            tick(60, 0.8, user=user),
            tick(90, 0.2, user=user),
        ]

    rep = evaluate(day("a") + day("b"), budgets=[1, 2])
    assert (rep.decisions, rep.onsets, rep.user_days) == (10, 2, 2)
    one, two = rep.budgets
    assert (one.alerts, one.precision, one.recall) == (2, 1.0, 1.0)
    assert (two.alerts, two.alerts_per_day, two.precision, two.recall) == (4, 2.0, 0.5, 1.0)
    # Without the lead time, the alert a minute early counts for nothing.
    strict = evaluate(day("a") + day("b"), budgets=[1], horizon=timedelta(0)).budgets[0]
    assert (strict.precision, strict.recall) == (0.0, 0.0)


def test_average_precision() -> None:
    perfect = [tick(0, 0.9, True), tick(1, 0.1), tick(2, 0.2)]
    worst = [tick(0, 0.1, True), tick(1, 0.9), tick(2, 0.8)]
    assert average_precision(perfect) == 1.0
    assert average_precision(worst) == 1 / 3
    assert average_precision([tick(0, 0.5, True), tick(1, 0.5)]) == 0.5  # tie: onset ranked last
    assert average_precision([tick(0, 0.5)]) is None
