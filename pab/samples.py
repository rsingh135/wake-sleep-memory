"""Build "does the user need help now?" decision samples from ProAgentBench logs.

The public dataset ships raw event streams but not the paper's labeled sample file, so we
construct samples ourselves:

* **Positive** — the onset of an LLM-usage session: an LLM event whose previous event is not an
  LLM event (or came long ago). Continuing an ongoing chat is trivially predictable and is not
  counted. The decision time is the onset's start; the label carries the user's actual query.
* **Negative** — the start of a non-LLM event that does not directly follow an LLM session,
  matched to each positive from the same user and split, preferring the same foreground app
  just before the decision (hard negatives), then the closest hour of day.

Every sample needs at least one visible event in the observation window, so that idle gaps are
excluded. Inputs are built only from events that started strictly before the decision time; the
target event itself is never visible. :func:`visible_history` enforces this.

Each user's days are split chronologically: the first ``warmup_frac`` of active days only build
memory, and the remaining days are scored.

Most positives come right after an earlier chatbot use that is still inside the agent's
observation window: the user is bouncing between a task and the chatbot, which the agent can
see without memory. Each sample therefore records the minutes since the user's last chatbot use,
and is **fresh** when none is visible in the window. Fresh decisions are where memory has to
earn its keep, so results are reported per stratum and the scored subset over-represents them.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import BaseModel

from pab.loader import Event, UserLog, load_all

Split = Literal["warmup", "eval"]
EvidenceKind = Literal["query", "conversation", "response", "window"]


class SampleConfig(BaseModel):
    window: timedelta = timedelta(minutes=5)
    onset_gap: timedelta = timedelta(minutes=2)
    warmup_frac: float = 0.4
    neg_per_pos: float = 1.0
    seed: int = 0


class DecisionSample(BaseModel):
    sample_id: str
    user_id: str
    time: datetime
    target_event_id: str
    need_help: bool
    query: str | None = None
    intent_evidence: str | None = None
    intent_evidence_kind: EvidenceKind | None = None
    split: Split
    day_index: int
    context_app: str
    minutes_since_llm: float | None = None  # None: no earlier chatbot use (or an old file)
    fresh: bool | None = None  # no chatbot use in the observation window; None: unknown


Stratum = Literal["fresh", "in-window", "unknown"]


def stratum(s: DecisionSample) -> Stratum:
    if s.fresh is None:
        return "unknown"
    return "fresh" if s.fresh else "in-window"


def visible_history(events: Sequence[Event], t: datetime, window: timedelta) -> list[Event]:
    """Events seen in ``[t - window, t)``; never anything at or after ``t``."""
    starts = [e.start for e in events]
    lo = bisect.bisect_left(starts, t - window)
    hi = bisect.bisect_left(starts, t)
    visible = list(events[lo:hi])
    assert all(e.start < t for e in visible)
    return visible


def llm_onsets(log: UserLog, gap: timedelta) -> list[Event]:
    """First event of each LLM-usage session."""
    onsets: list[Event] = []
    prev: Event | None = None
    for e in log:
        if e.is_llm and (prev is None or not prev.is_llm or e.start - prev.end > gap):
            onsets.append(e)
        prev = e
    return onsets


def split_days(log: UserLog, warmup_frac: float) -> dict[str, tuple[Split, int]]:
    """Map each active day to (split, day index). At least one day is always scored."""
    days = log.days
    n_warm = min(len(days) - 1, math.ceil(warmup_frac * len(days))) if len(days) > 1 else 0
    return {d: ("warmup" if i < n_warm else "eval", i) for i, d in enumerate(days)}


def intent_evidence(e: Event) -> tuple[str, EvidenceKind] | None:
    """Best available text for labeling what the user wanted from an LLM event.

    Many events lack ``user_queries`` but keep the full conversation or the responses; for
    the rest, a chat window's title often names the conversation. Labels only, never shown.
    """
    if e.queries:
        return e.queries[0], "query"
    if e.conversation.strip():
        return e.conversation, "conversation"
    if e.responses:
        return e.responses[0], "response"
    if e.window.strip():
        return e.window, "window"
    return None


def _context_app(history: list[Event]) -> str:
    return history[-1].application if history else ""


def candidates(
    log: UserLog, cfg: SampleConfig
) -> tuple[list[DecisionSample], list[DecisionSample]]:
    """Every moment a decision could be asked for: ``(positives, negative pool)``."""
    events = log.events
    day_split = split_days(log, cfg.warmup_frac)
    llm_events = [e for e in events if e.is_llm]
    llm_starts = [e.start for e in llm_events]
    latest_end = list(itertools.accumulate((e.end for e in llm_events), max))

    def minutes_since_llm(t: datetime) -> float | None:
        i = bisect.bisect_left(llm_starts, t)  # chatbot events that started before t
        if not i:
            return None
        return max(0.0, (t - latest_end[i - 1]).total_seconds() / 60)

    def make(e: Event, positive: bool) -> DecisionSample | None:
        history = visible_history(events, e.start, cfg.window)
        if not history:
            return None
        split, day_index = day_split[e.day]
        since = minutes_since_llm(e.start)
        evidence = intent_evidence(e) if positive else None
        return DecisionSample(
            sample_id=f"{e.event_id}:{'pos' if positive else 'neg'}",
            user_id=log.user_id,
            time=e.start,
            target_event_id=e.event_id,
            need_help=positive,
            query=e.queries[0] if positive and e.queries else None,
            intent_evidence=evidence[0] if evidence else None,
            intent_evidence_kind=evidence[1] if evidence else None,
            split=split,
            day_index=day_index,
            context_app=_context_app(history),
            minutes_since_llm=since,
            fresh=since is None or since > cfg.window.total_seconds() / 60,
        )

    positives = [s for e in llm_onsets(log, cfg.onset_gap) if (s := make(e, True))]

    # Mirror the onset rule for negatives: skip moments right after an LLM session ends, or
    # "the previous event was an LLM chat" becomes a label shortcut.
    def just_left_llm(i: int) -> bool:
        prev = events[i - 1] if i else None
        return prev is not None and prev.is_llm and events[i].start - prev.end <= cfg.onset_gap

    pool = [
        s
        for i, e in enumerate(events)
        if not e.is_llm and not just_left_llm(i) and (s := make(e, False))
    ]
    return positives, pool


def build_user_samples(log: UserLog, cfg: SampleConfig) -> list[DecisionSample]:
    """Positives and matched hard negatives for one user."""
    rng = random.Random(f"{cfg.seed}:{log.user_id}")
    positives, pool = candidates(log, cfg)

    # Index the negative pool by (split, context app) for hard-negative matching.
    by_key: dict[tuple[str, str], list[DecisionSample]] = defaultdict(list)
    for s in pool:
        by_key[(s.split, s.context_app)].append(s)
    for bucket in by_key.values():
        rng.shuffle(bucket)
    used: set[str] = set()

    def take(pos: DecisionSample) -> DecisionSample | None:
        for s in by_key.get((pos.split, pos.context_app), []):
            if s.sample_id not in used:
                return s
        remaining = [s for s in pool if s.split == pos.split and s.sample_id not in used]
        if not remaining:
            return None

        def hour_gap(s: DecisionSample) -> int:
            d = abs(s.time.hour - pos.time.hour)
            return min(d, 24 - d)

        best = min(hour_gap(s) for s in remaining)
        return rng.choice([s for s in remaining if hour_gap(s) == best])

    negatives: list[DecisionSample] = []
    n_neg = round(cfg.neg_per_pos * len(positives))
    for pos in rng.sample(positives, len(positives)):
        if len(negatives) >= n_neg:
            break
        if neg := take(pos):
            used.add(neg.sample_id)
            negatives.append(neg)

    return sorted(positives + negatives, key=lambda s: (s.time, s.sample_id))


def build_samples(logs: dict[str, UserLog], cfg: SampleConfig) -> list[DecisionSample]:
    return [s for log in logs.values() for s in build_user_samples(log, cfg)]


def _take(rng: random.Random, cell: list[DecisionSample], k: int, fresh_share: float):
    """``k`` samples from one cell, at least ``fresh_share`` of them fresh when available."""
    fresh = [s for s in cell if s.fresh]
    rest = [s for s in cell if not s.fresh]
    n_fresh = min(len(fresh), max(math.ceil(k * fresh_share), k - len(rest)))
    return rng.sample(fresh, n_fresh) + rng.sample(rest, k - n_fresh)


def _per_user_level(caps: dict[str, int], pairs: int) -> int:
    """Pairs per user, equal for everyone who has that many, with what short users leave
    unused shared among the rest. Equals ``pairs // users`` (at least 1) when nobody is short,
    so subsets drawn before this redistribution existed are unchanged."""
    level = max(1, pairs // len(caps))
    fixed: set[str] = set()
    while short := [u for u in caps if u not in fixed and caps[u] < level]:
        fixed.update(short)
        rest = len(caps) - len(fixed)
        if not rest:
            break
        level = max(level, (pairs - sum(caps[u] for u in fixed)) // rest)
    return level


def subsample_eval(
    samples: list[DecisionSample], n_total: int, seed: int = 0, fresh_share: float = 0.5
) -> list[DecisionSample]:
    """Scored subset: about equal samples per user (quota a user cannot fill goes to the
    others), balanced labels within each user, and up to
    ``fresh_share`` of each user's positives and negatives drawn from fresh decisions.

    Fresh positives are scarce (about one in eight), so in practice every one is kept.
    """
    rng = random.Random(seed)
    groups: dict[tuple[str, bool], list[DecisionSample]] = defaultdict(list)
    for s in samples:
        if s.split == "eval":
            groups[(s.user_id, s.need_help)].append(s)
    users = sorted({u for u, _ in groups})
    if not users:
        return []
    caps = {u: min(len(groups.get((u, True), [])), len(groups.get((u, False), []))) for u in users}
    level = _per_user_level(caps, n_total // 2)
    chosen: list[DecisionSample] = []
    for user in users:
        cells = [groups.get((user, True), []), groups.get((user, False), [])]
        k = min(level, caps[user])
        for cell in cells:
            chosen.extend(_take(rng, cell, k, fresh_share))
    return sorted(chosen, key=lambda s: (s.user_id, s.time))


def fingerprint(samples: Sequence[DecisionSample]) -> str:
    """Short hash of the chosen sample ids, so runs can be checked to use the same set."""
    blob = "\n".join(sorted(s.sample_id for s in samples))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def write_jsonl(samples: list[DecisionSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[DecisionSample]:
    with path.open(encoding="utf-8") as f:
        return [DecisionSample.model_validate_json(line) for line in f if line.strip()]


def main(
    data_dir: Annotated[Path, typer.Option(help="Directory with participant JSON logs.")] = Path(
        "data/raw"
    ),
    out: Annotated[Path, typer.Option(help="Output JSONL of all samples.")] = Path(
        "data/samples/all.jsonl"
    ),
    eval_out: Annotated[Path, typer.Option(help="Output JSONL of the scored subset.")] = Path(
        "data/samples/eval_subset.jsonl"
    ),
    n_eval: Annotated[int, typer.Option(help="Target size of the scored subset.")] = 2000,
    min_days: Annotated[int, typer.Option(help="Only users with at least this many days.")] = 7,
    seed: int = 0,
) -> None:
    logs = {u: log for u, log in load_all(data_dir).items() if len(log.days) >= min_days}
    samples = build_samples(logs, SampleConfig(seed=seed))
    write_jsonl(samples, out)
    subset = subsample_eval(samples, n_eval, seed)
    write_jsonl(subset, eval_out)

    typer.echo(f"users (>= {min_days} days): {', '.join(sorted(logs))}")
    for user in sorted(logs):
        mine = [s for s in samples if s.user_id == user]
        pos = sum(s.need_help for s in mine)
        evals = sum(s.split == "eval" for s in mine)
        typer.echo(f"  {user}: {len(mine)} samples ({pos} pos), {evals} in eval days")
    typer.echo(f"all: {len(samples)} -> {out}")
    typer.echo(f"eval subset: {len(subset)} -> {eval_out}  (fingerprint {fingerprint(subset)})")
    for st in ("fresh", "in-window"):
        mine = [s for s in subset if stratum(s) == st]
        pos = sum(s.need_help for s in mine)
        typer.echo(f"  {st}: {len(mine)} ({pos} pos, {len(mine) - pos} neg)")


if __name__ == "__main__":
    typer.run(main)
