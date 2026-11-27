from datetime import timedelta
from pathlib import Path

from harness.inspect_memory import CountingLLM, snapshots
from harness.llm import Completion, Usage
from memory.baselines.recency import RecencyMemory
from pab.loader import load_user
from screenpipe.loader import Frame, segment, to_log
from tests.fakes import FakeLLM, SpyMemory


def test_one_snapshot_per_sleep_and_none_past_the_cutoff(two_day_user: Path) -> None:
    log = load_user(two_day_user)  # 9 events on each of two days
    shots = snapshots(log, RecencyMemory(), days=2, sleep_gap=timedelta(hours=4), budget=8000)
    assert [label for label, _ in shots] == ["sleep before 2025-12-02 09:00", "end of 2025-12-02"]
    first_day, both_days = shots[0][1], shots[1][1]
    assert len(first_day.splitlines()) == 9
    assert len(both_days.splitlines()) == 18

    one = snapshots(log, RecencyMemory(), days=1, sleep_gap=timedelta(hours=4), budget=8000)
    assert [label for label, _ in one] == ["end of 2025-12-01"]
    assert "12-02" not in one[0][1]


def test_counting_llm_totals_calls_by_tag() -> None:
    class Billed(FakeLLM):
        def complete(self, *, model: str, system: str, prompt: str, **kw) -> Completion:
            out = super().complete(model=model, system=system, prompt=prompt, **kw)
            return out.model_copy(update={"usage": Usage(input_tokens=1_000_000)})

    llm = CountingLLM(Billed())
    for tag in ("a", "a", "b"):
        llm.complete(model="claude-haiku-5-5", system="s", prompt="p", tag=tag)
    assert llm.calls == {"a": 2, "b": 1}
    # Haiku input is $0.10 per million tokens.
    assert round(llm.usd["a"], 6) == 0.2 and round(llm.usd["b"], 6) == 0.1


def test_recall_is_shown_at_each_chatbot_session_start_from_the_window_before_it() -> None:
    from datetime import datetime

    t0 = datetime(2026, 11, 28, 9, 0, 0)

    def frame(i: int, minutes: float, app: str, url: str = "") -> Frame:
        return Frame(i, t0 + timedelta(minutes=minutes), app, "w", url)

    chat = "https://chatgpt.com/"
    log = to_log(
        segment(
            [
                frame(1, 0, "Code"),
                frame(2, 8, "Mail"),
                frame(3, 10, "Arc", chat),  # session 1
                frame(4, 11, "ChatGPT"),  # still the same visit: no second recall
                frame(5, 12, "Code"),
                frame(6, 13, "Arc", chat),  # session 2
            ]
        )
    )

    class WindowMemory(SpyMemory):
        def recall(self, ctx, budget_tokens):  # noqa: ANN001
            return f"{budget_tokens}:" + ",".join(e.application for e in ctx.recent)

    shots = snapshots(
        log, WindowMemory(), days=1, sleep_gap=timedelta(hours=4), budget=400, recall_budget=150
    )
    recalls = [(label, text) for label, text in shots if label.startswith("recall at")]
    assert recalls == [
        ("recall at ChatGPT session 2026-11-28 09:10", "150:Mail"),  # Code ended before the window
        ("recall at ChatGPT session 2026-11-28 09:13", "150:Mail,Arc,ChatGPT,Code"),
    ]
    # Without a recall budget the output is the sleeps and the end, as before.
    plain = snapshots(log, WindowMemory(), days=1, sleep_gap=timedelta(hours=4), budget=400)
    assert [label for label, _ in plain] == ["end of 2026-11-28"]
