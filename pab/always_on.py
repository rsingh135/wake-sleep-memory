"""Decision points for an always-on agent: every moment of the scored days, not a balanced few.

``pab.samples`` draws one matched negative per positive, which makes half the decisions
positive. An agent that is always on faces the real mix: it is asked at the start of every
activity, and the person turns to a chatbot at only a few of them. This module writes that
stream for each user's scored days:

* a **positive** at every chatbot-session onset, as in ``pab.samples`` (same ids, so the
  intent labels still apply);
* a **negative** at the start of every other event that could be sampled there (not inside or
  right after a chatbot session, with something visible in the window), thinned so that kept
  negatives are at least ``min_spacing`` apart. Thinning is off by default: on the main set
  the full stream is about 11,000 decisions with 18% onsets, and a 60-second spacing already
  drops most negatives (48% onsets), which is no longer the mix an always-on agent faces.

Score a run on this stream with ``evaluation.always_on``.

Usage:
    uv run python -m pab.always_on
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer

from pab.loader import UserLog, load_all
from pab.samples import (
    DecisionSample,
    SampleConfig,
    candidates,
    fingerprint,
    write_jsonl,
)


def build_user_ticks(
    log: UserLog, cfg: SampleConfig, min_spacing: timedelta = timedelta(0)
) -> list[DecisionSample]:
    """Every decision point in the user's scored days, in time order."""
    positives, pool = candidates(log, cfg)
    ticks = [s for s in positives if s.split == "eval"]
    last = None
    for s in sorted(pool, key=lambda s: (s.time, s.sample_id)):
        if s.split != "eval" or (last is not None and s.time - last < min_spacing):
            continue
        ticks.append(s)
        last = s.time
    return sorted(ticks, key=lambda s: (s.time, s.sample_id))


def main(
    data_dir: Annotated[Path, typer.Option(help="Directory with participant JSON logs.")] = Path(
        "data/raw"
    ),
    out: Annotated[Path, typer.Option()] = Path("data/samples/always_on.jsonl"),
    min_days: Annotated[int, typer.Option(help="Only users with at least this many days.")] = 7,
    min_spacing: Annotated[
        int, typer.Option(help="Seconds between kept negatives; 0 keeps every one.")
    ] = 0,
) -> None:
    logs = {u: log for u, log in load_all(data_dir).items() if len(log.days) >= min_days}
    cfg = SampleConfig()
    ticks: list[DecisionSample] = []
    for user in sorted(logs):
        mine = build_user_ticks(logs[user], cfg, timedelta(seconds=min_spacing))
        days = len({s.time.date() for s in mine})
        typer.echo(
            f"  {user}: {len(mine)} decisions over {days} days, "
            f"{sum(s.need_help for s in mine)} help-seeking onsets"
        )
        ticks.extend(mine)
    write_jsonl(ticks, out)
    pos = sum(s.need_help for s in ticks)
    typer.echo(f"all: {len(ticks)} decisions, {pos} onsets ({pos / max(1, len(ticks)):.1%})")
    typer.echo(f"-> {out}  (fingerprint {fingerprint(ticks)})")


if __name__ == "__main__":
    typer.run(main)
