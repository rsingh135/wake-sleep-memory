from datetime import timedelta
from pathlib import Path

from pab.loader import load_user
from pab.samples import (
    SampleConfig,
    build_user_samples,
    llm_onsets,
    split_days,
    subsample_eval,
    visible_history,
)
from tests.factories import BASE, raw_event, write_user

CFG = SampleConfig()


def test_only_session_onsets_are_positive(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    onsets = llm_onsets(log, CFG.onset_gap)
    # Each day has a two-event LLM session; only the first event of each counts.
    assert len(onsets) == 2
    assert all(o.queries == ["how to x"] for o in onsets)


def test_no_leakage_into_visible_history(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    by_id = {e.event_id: e for e in log}
    for s in build_user_samples(log, CFG):
        history = visible_history(log.events, s.time, CFG.window)
        assert history, "idle decision points must be excluded"
        assert all(e.start < s.time for e in history)
        assert s.target_event_id not in {e.event_id for e in history}
        if s.need_help:
            rendered = "\n".join(e.render() for e in history)
            assert s.query not in rendered
            assert by_id[s.target_event_id].is_llm


def test_negatives_match_split_and_are_non_llm(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    by_id = {e.event_id: e for e in log}
    samples = build_user_samples(log, CFG)
    pos = [s for s in samples if s.need_help]
    neg = [s for s in samples if not s.need_help]
    assert len(neg) == len(pos)
    assert all(not by_id[s.target_event_id].is_llm for s in neg)
    for split in ("warmup", "eval"):
        assert sum(s.split == split for s in pos) == sum(s.split == split for s in neg)


def test_split_is_chronological_and_scores_last_day(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    split = split_days(log, 0.4)
    assert [split[d][0] for d in log.days] == ["warmup", "eval"]
    single = load_user(
        write_user(
            two_day_user.parent / "志愿者902.json",
            "p902",
            [
                raw_event("p902", 1, BASE),
                raw_event("p902", 2, BASE + timedelta(minutes=1)),
            ],
        )
    )
    assert split_days(single, 0.4)[single.days[0]][0] == "eval"


def test_idle_gap_excludes_decision(tmp_path: Path) -> None:
    events = [
        raw_event("p903", 1, BASE, 30),
        raw_event("p903", 2, BASE + timedelta(hours=2), 30, app="chat.exe", llm=True),
    ]
    log = load_user(write_user(tmp_path / "志愿者903.json", "p903", events))
    assert build_user_samples(log, CFG) == []


def test_samples_are_deterministic(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    assert build_user_samples(log, CFG) == build_user_samples(log, CFG)


def test_subsample_balances_labels(two_day_user: Path) -> None:
    samples = build_user_samples(load_user(two_day_user), CFG)
    subset = subsample_eval(samples, n_total=10)
    assert subset and all(s.split == "eval" for s in subset)
    assert sum(s.need_help for s in subset) * 2 == len(subset)


def test_negatives_never_directly_follow_llm_session(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    index = {e.event_id: i for i, e in enumerate(log.events)}
    for s in build_user_samples(log, CFG):
        prev = log.events[index[s.target_event_id] - 1]
        if not s.need_help:
            assert not (prev.is_llm and s.time - prev.end <= CFG.onset_gap)
