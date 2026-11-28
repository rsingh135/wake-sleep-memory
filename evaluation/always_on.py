"""Score a run as an always-on agent that may only interrupt so often.

The run must be over the ``pab.always_on`` stream (every decision point of the scored days).
At each decision the agent gave a probability that the person is about to seek help. Here that
becomes behaviour: the agent **speaks** when the probability reaches a threshold and it has not
spoken to this person within ``cooldown``. The threshold is set by an **interruption budget**
(alerts per active day): for each user it is the lowest threshold that keeps every *other*
user within the budget on average, so no user's own outcomes choose their threshold.

Reported per budget:

* alerts per active day actually spent;
* precision: the share of alerts followed, within ``horizon``, by the person starting a
  chatbot session;
* recall: the share of those session starts that an alert preceded within ``horizon``.

Average precision over all decisions is reported once, with the base rate as its chance level.

Usage:
    uv run python -m evaluation.always_on runs/<name> --samples data/samples/always_on.jsonl
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from evaluation.report import score
from harness.runner import read_records
from pab.samples import read_jsonl

# Alerts per active day. On the main set people start about 39 chatbot sessions per active
# day, so the top budget is roughly "speak as often as they actually ask".
BUDGETS = (2.0, 5.0, 10.0, 20.0, 40.0)


@dataclass(frozen=True)
class Tick:
    user: str
    time: datetime
    score: float
    onset: bool  # the person starts a chatbot session at this moment


class BudgetScores(BaseModel):
    budget: float  # alerts per active day the threshold was fit to
    alerts_per_day: float
    alerts: int
    precision: float
    recall: float


class AlwaysOnReport(BaseModel):
    decisions: int
    onsets: int
    user_days: int
    average_precision: float | None
    budgets: list[BudgetScores]


def speak(ticks: Sequence[Tick], threshold: float, cooldown: timedelta) -> list[Tick]:
    """One user's ticks, in time order, at which the agent speaks."""
    spoken: list[Tick] = []
    for t in ticks:
        if t.score >= threshold and (not spoken or t.time - spoken[-1].time >= cooldown):
            spoken.append(t)
    return spoken


def _days(ticks: Sequence[Tick]) -> int:
    return len({(t.user, t.time.date()) for t in ticks})


def fit_threshold(by_user: dict[str, list[Tick]], budget: float, cooldown: timedelta) -> float:
    """Lowest threshold whose alerts per active day, over these users, stay within budget."""
    ticks = [t for user in by_user.values() for t in user]
    days = _days(ticks)
    for threshold in sorted({t.score for t in ticks}):
        alerts = sum(len(speak(user, threshold, cooldown)) for user in by_user.values())
        if alerts <= budget * days:
            return threshold
    return float("inf")  # even the top score alone overspends: never speak


def average_precision(ticks: Sequence[Tick]) -> float | None:
    """Area under precision-recall, ties broken pessimistically. ``None`` with no onsets."""
    total = sum(t.onset for t in ticks)
    if not total:
        return None
    hits, area = 0, 0.0
    for rank, t in enumerate(sorted(ticks, key=lambda t: (-t.score, t.onset)), 1):
        if t.onset:
            hits += 1
            area += hits / rank
    return area / total


def evaluate(
    ticks: Sequence[Tick],
    budgets: Sequence[float] = BUDGETS,
    cooldown: timedelta = timedelta(minutes=10),
    horizon: timedelta = timedelta(minutes=2),
) -> AlwaysOnReport:
    by_user: dict[str, list[Tick]] = defaultdict(list)
    for t in sorted(ticks, key=lambda t: t.time):
        by_user[t.user].append(t)
    onsets = {u: [t.time for t in user if t.onset] for u, user in by_user.items()}
    days = _days(ticks)
    rows: list[BudgetScores] = []
    for budget in budgets:
        alerts = good = caught = 0
        for user, mine in by_user.items():
            others = {u: v for u, v in by_user.items() if u != user} or by_user
            spoken = [
                t.time for t in speak(mine, fit_threshold(others, budget, cooldown), cooldown)
            ]
            alerts += len(spoken)
            for at in spoken:  # an onset at or within ``horizon`` after the alert
                i = bisect.bisect_left(onsets[user], at)
                good += i < len(onsets[user]) and onsets[user][i] - at <= horizon
            for onset in onsets[user]:  # an alert at or within ``horizon`` before the onset
                i = bisect.bisect_right(spoken, onset)
                caught += i > 0 and onset - spoken[i - 1] <= horizon
        rows.append(
            BudgetScores(
                budget=budget,
                alerts_per_day=alerts / days if days else 0.0,
                alerts=alerts,
                precision=good / alerts if alerts else 0.0,
                recall=caught / sum(map(len, onsets.values())) if any(onsets.values()) else 0.0,
            )
        )
    return AlwaysOnReport(
        decisions=len(ticks),
        onsets=sum(t.onset for t in ticks),
        user_days=days,
        average_precision=average_precision(ticks),
        budgets=rows,
    )


def format_always_on(rep: AlwaysOnReport) -> str:
    base = rep.onsets / rep.decisions if rep.decisions else 0.0
    ap = "n/a" if rep.average_precision is None else f"{rep.average_precision:.3f}"
    lines = [
        f"always-on: {rep.decisions} decisions over {rep.user_days} user-days, "
        f"{rep.onsets} help-seeking onsets (base rate {base:.3f})",
        f"  average precision {ap}",
    ]
    for b in rep.budgets:
        lines.append(
            f"  budget {b.budget:g}/day: spoke {b.alerts_per_day:.2f}/day ({b.alerts} alerts)  "
            f"precision {b.precision:.3f}  recall {b.recall:.3f}"
        )
    return "\n".join(lines)


def main(
    run_dir: Annotated[Path, typer.Argument(help="Run directory with decisions.jsonl.")],
    samples: Annotated[Path, typer.Option(help="The always-on stream the run used.")] = Path(
        "data/samples/always_on.jsonl"
    ),
    cooldown: Annotated[int, typer.Option(help="Minutes of silence after speaking.")] = 10,
    horizon: Annotated[int, typer.Option(help="Minutes an alert may lead the onset by.")] = 2,
) -> None:
    times = {s.sample_id: s.time for s in read_jsonl(samples)}
    records = read_records(run_dir / "decisions.jsonl")
    missing = [r.sample_id for r in records if r.sample_id not in times]
    if missing:
        raise typer.BadParameter(f"{len(missing)} decisions of this run are not in {samples}")
    if len(records) < len(times):
        typer.echo(
            f"warning: run covers {len(records)} of {len(times)} decisions in {samples}; "
            "alerts per day are only meaningful on the whole stream"
        )
    ticks = [
        Tick(r.user_id, times[r.sample_id], score(r), r.need_help_true)
        for r in records
        if r.decision.need_help is not None
    ]
    typer.echo(
        format_always_on(
            evaluate(
                ticks, cooldown=timedelta(minutes=cooldown), horizon=timedelta(minutes=horizon)
            )
        )
    )


if __name__ == "__main__":
    typer.run(main)
