from pathlib import Path

from pab.loader import load_all, load_user, participant_files
from tests.factories import BASE, raw_event, write_user


def test_events_sorted_and_typed(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    starts = [e.start for e in log]
    assert starts == sorted(starts)
    assert log.user_id == "p900"
    assert len(log.days) == 2
    llm = [e for e in log if e.is_llm]
    assert llm and all(e.queries for e in llm)
    assert all(e.application for e in log)


def test_render_hides_pipeline_text(two_day_user: Path) -> None:
    log = load_user(two_day_user)
    for e in log:
        assert "must never see" not in e.render()


def test_render_can_hide_queries(two_day_user: Path) -> None:
    llm_event = next(e for e in load_user(two_day_user) if e.is_llm)
    assert "asked AI" in llm_event.render()
    assert "asked AI" not in llm_event.render(include_queries=False)


def test_participant_files_numeric_order(tmp_path: Path) -> None:
    for n in (10, 2, 1):
        (tmp_path / f"志愿者{n}.json").write_text("{}")
    (tmp_path / "croissant.json").write_text("{}")
    names = [p.name for p in participant_files(tmp_path)]
    assert names == ["志愿者1.json", "志愿者2.json", "志愿者10.json"]


def test_load_all_keys_by_participant(two_day_user: Path) -> None:
    logs = load_all(two_day_user.parent)
    assert list(logs) == ["p900"]


def test_missing_end_time_falls_back_to_last_screen(tmp_path: Path) -> None:
    event = raw_event("p901", 1, BASE, 60)
    event["end_time"] = None
    log = load_user(write_user(tmp_path / "志愿者901.json", "p901", [event]))
    assert log.events[0].end == BASE
