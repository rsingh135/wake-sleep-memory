from datetime import timedelta
from pathlib import Path

from pab.loader import load_user
from pab.samples import (
    DecisionSample,
    SampleConfig,
    build_user_samples,
    fingerprint,
    llm_onsets,
    split_days,
    stratum,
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


def test_intent_evidence_falls_back_when_query_missing(tmp_path: Path) -> None:
    events = [raw_event("p904", 1, BASE, 30), raw_event("p904", 2, BASE + timedelta(seconds=40))]
    chat = raw_event(
        "p904", 3, BASE + timedelta(seconds=80), 30, app="chat.exe", window="Fix my regex", llm=True
    )
    chat["conversation"] = {"user_queries": [], "full_conversation": "", "llm_responses": []}
    log = load_user(write_user(tmp_path / "志愿者904.json", "p904", [*events, chat]))
    (pos,) = [s for s in build_user_samples(log, CFG) if s.need_help]
    assert pos.query is None
    assert (pos.intent_evidence, pos.intent_evidence_kind) == ("Fix my regex", "window")


def test_intent_evidence_prefers_query(two_day_user: Path) -> None:
    for s in build_user_samples(load_user(two_day_user), CFG):
        if s.need_help:
            assert (s.intent_evidence, s.intent_evidence_kind) == ("how to x", "query")
        else:
            assert s.intent_evidence is None


def test_minutes_since_llm_and_freshness(tmp_path: Path) -> None:
    def at(minutes: float):
        return BASE + timedelta(minutes=minutes)

    events = [
        raw_event("p905", 1, at(0), 60),
        raw_event("p905", 2, at(2), 60, app="chat.exe", llm=True),  # ends at 3
        raw_event("p905", 3, at(5), 60),  # right after the chat: never a negative
        raw_event("p905", 4, at(7), 60),  # 4 min after the chat: in-window negative
        raw_event("p905", 5, at(9), 60, app="chat.exe", llm=True),  # 6 min after: fresh
        raw_event("p905", 6, at(16), 60),  # 6 min after the second chat: fresh
        raw_event("p905", 7, at(20), 60),  # 10 min after: fresh
    ]
    log = load_user(write_user(tmp_path / "志愿者905.json", "p905", events))
    got = {
        s.target_event_id.rsplit("_", 1)[1]: (s.need_help, s.minutes_since_llm, s.fresh)
        for s in build_user_samples(log, CFG)
    }
    expected = {
        "2": (True, None, True),
        "4": (False, 4.0, False),
        "5": (True, 6.0, True),
        "6": (False, 6.0, True),
        "7": (False, 10.0, True),
    }
    # Both positives; negatives are a matched draw from the eligible ones.
    assert {k for k, v in got.items() if v[0]} == {"2", "5"}
    assert len(got) == 4 and all(expected[k] == v for k, v in got.items())


def _sample(i: int, need_help: bool, fresh: bool, user: str = "u") -> DecisionSample:
    return DecisionSample(
        sample_id=f"{user}{i}",
        user_id=user,
        time=BASE + timedelta(minutes=i),
        target_event_id=f"e{i}",
        need_help=need_help,
        split="eval",
        day_index=0,
        context_app="a",
        fresh=fresh,
    )


def test_subsample_keeps_scarce_fresh_samples() -> None:
    # 2 fresh of 20 positives; 10 fresh of 20 negatives.
    pos = [_sample(i, True, i < 2) for i in range(20)]
    neg = [_sample(100 + i, False, i < 10) for i in range(20)]
    subset = subsample_eval(pos + neg, n_total=10, fresh_share=0.5)
    chosen_pos = [s for s in subset if s.need_help]
    chosen_neg = [s for s in subset if not s.need_help]
    assert len(chosen_pos) == len(chosen_neg) == 5
    assert sum(bool(s.fresh) for s in chosen_pos) == 2  # every fresh positive
    assert sum(bool(s.fresh) for s in chosen_neg) == 3  # ceil(5 * 0.5)
    assert stratum(chosen_pos[0]) in ("fresh", "in-window")
    assert stratum(_sample(0, True, True).model_copy(update={"fresh": None})) == "unknown"


def _user(user: str, pairs: int) -> list[DecisionSample]:
    return [_sample(i, True, i % 3 == 0, user) for i in range(pairs)] + [
        _sample(1000 + i, False, i % 3 == 0, user) for i in range(pairs)
    ]


def test_subsample_gives_unused_quota_to_users_with_samples_left() -> None:
    samples = _user("big1", 50) + _user("big2", 50) + _user("small", 4)
    subset = subsample_eval(samples, n_total=60)  # 10 pairs per user, but "small" has 4
    per_user = {u: sum(s.user_id == u for s in subset) for u in ("big1", "big2", "small")}
    assert per_user == {"big1": 26, "big2": 26, "small": 8}  # 13 + 13 + 4 pairs = 30
    assert sum(s.need_help for s in subset) == len(subset) // 2


def test_subsample_is_unchanged_when_no_user_runs_short() -> None:
    samples = _user("a", 30) + _user("b", 40)
    subset = subsample_eval(samples, n_total=40, seed=3)
    assert {u: sum(s.user_id == u for s in subset) for u in "ab"} == {"a": 20, "b": 20}
    assert subset == subsample_eval(samples, n_total=40, seed=3)


def test_subsample_stops_at_what_exists() -> None:
    subset = subsample_eval(_user("a", 5) + _user("b", 3), n_total=1000)
    assert len(subset) == 16


def test_fingerprint_identifies_the_set_not_its_order() -> None:
    samples = _user("a", 5)
    assert fingerprint(samples) == fingerprint(list(reversed(samples)))
    assert fingerprint(samples) != fingerprint(samples[1:])
    assert len(fingerprint(samples)) == 12
