"""Summarize a run: timing, ranking (AUROC), intent, parse failures, per-user accuracy, cost.

Results are also broken down by stratum (fresh / in-window) and by how much history the agent
had seen before each decision (see :class:`History`).

Re-score a finished run (e.g. after relabeling intents) without any API calls:
    uv run python -m evaluation.report runs/a0-pilot
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from evaluation.metrics import (
    BinaryScores,
    IntentScores,
    ThresholdScores,
    auroc,
    binary_scores,
    crossfit_threshold_accuracy,
    intent_scores,
)
from harness.llm import DECISION_MODEL
from harness.runner import DecisionRecord, RunConfig, read_records, sleep_times
from pab.label_intents import IntentLabel, read_labels
from pab.loader import load_all
from pab.samples import read_jsonl, stratum


def _label(labels: dict[str, IntentLabel], sample_id: str, source: str | None = None) -> str | None:
    lab = labels.get(sample_id)
    if lab is None or (source and lab.source != source):
        return None
    return lab.intent


def score(r: DecisionRecord) -> float:
    """The agent's probability of need-help; its yes/no answer when confidence is missing."""
    d = r.decision
    return d.confidence if d.confidence is not None else float(bool(d.need_help))


class StratumScores(BaseModel):
    n: int
    positives: int
    accuracy: float
    false_alarm_rate: float
    auroc: float | None


class HistoryScores(StratumScores):
    mean_sleeps: float | None  # None when no decision in the bucket has known history


class History(BaseModel):
    """How much of a user's past the agent has seen before one decision.

    ``days`` counts distinct *active* days (days with any event) strictly before the decision's
    day; calendar days with no activity do not count, since users have gaps. It equals the
    sample's ``day_index``. ``sleeps`` counts the consolidations the runner performs before the
    decision (a day change or a long idle gap, see :mod:`harness.runner`). ``user_days`` is the
    user's total active days in the dataset: the main analysis keeps users with at least
    :data:`MAIN_MIN_USER_DAYS` of them, the same cut as ``pab.samples --min-days``.
    """

    days: int
    sleeps: int
    user_days: int


HISTORY_BUCKETS = ((3, "<3d"), (7, "3-7d"), (14, "7-14d"), (None, "14+d"))
MAIN_MIN_USER_DAYS = 7


def history_bucket(days: int) -> str:
    return next(name for edge, name in HISTORY_BUCKETS if edge is None or days < edge)


class RunReport(BaseModel):
    condition: str
    n: int
    parse_failures: int
    timing: BinaryScores
    auroc: float | None
    crossfit: ThresholdScores
    missing_confidence: int
    intent: IntentScores
    intent_query_only: IntentScores
    per_user_accuracy: dict[str, float]
    by_stratum: dict[str, StratumScores] = {}
    by_history: dict[str, HistoryScores] = {}
    by_history_main: dict[str, HistoryScores] = {}  # users with >= MAIN_MIN_USER_DAYS
    mean_memory_tokens: float
    usd: float


def by_stratum(
    records: Sequence[DecisionRecord], strata: dict[str, str]
) -> dict[str, StratumScores]:
    """Timing and ranking within each stratum (e.g. fresh vs in-window decisions)."""
    groups: dict[str, list[DecisionRecord]] = defaultdict(list)
    for r in records:
        if r.decision.need_help is not None:
            groups[strata.get(r.sample_id, "unknown")].append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        y = [r.need_help_true for r in rs]
        t = binary_scores(y, [bool(r.decision.need_help) for r in rs])
        out[name] = StratumScores(
            n=len(rs),
            positives=sum(y),
            accuracy=t.accuracy,
            false_alarm_rate=t.false_alarm_rate,
            auroc=auroc(y, [score(r) for r in rs]),
        )
    return out


def by_history(
    records: Sequence[DecisionRecord], history: dict[str, History], min_user_days: int = 0
) -> dict[str, HistoryScores]:
    """Timing and ranking per days-of-history bucket, with the mean prior sleeps in each.

    With ``min_user_days``, only users with at least that many active days in total are kept;
    decisions with unknown history are then dropped, otherwise they form an ``unknown`` bucket.
    """

    def keep(r: DecisionRecord) -> bool:
        h = history.get(r.sample_id)
        return h.user_days >= min_user_days if h else not min_user_days

    kept = [r for r in records if keep(r)]
    buckets = {sid: history_bucket(h.days) for sid, h in history.items()}
    scores = by_stratum(kept, buckets)
    out = {}
    for name in [name for _, name in HISTORY_BUCKETS] + ["unknown"]:
        if name not in scores:
            continue
        sleeps = [
            history[r.sample_id].sleeps
            for r in kept
            if r.decision.need_help is not None and buckets.get(r.sample_id) == name
        ]
        out[name] = HistoryScores(
            **scores[name].model_dump(), mean_sleeps=sum(sleeps) / len(sleeps) if sleeps else None
        )
    return out


def summarize(
    records: Sequence[DecisionRecord],
    labels: dict[str, IntentLabel],
    strata: dict[str, str] | None = None,
    history: dict[str, History] | None = None,
) -> RunReport:
    parsed = [r for r in records if r.decision.need_help is not None]
    pred_intents = [r.decision.intent for r in parsed]
    y_true = [r.need_help_true for r in parsed]
    y_pred = [bool(r.decision.need_help) for r in parsed]
    by_user: dict[str, list[bool]] = defaultdict(list)
    for t, p, r in zip(y_true, y_pred, parsed, strict=True):
        by_user[r.user_id].append(t == p)
    return RunReport(
        condition=records[0].condition if records else "",
        n=len(records),
        parse_failures=len(records) - len(parsed),
        timing=binary_scores(y_true, y_pred),
        auroc=auroc(y_true, [score(r) for r in parsed]),
        crossfit=crossfit_threshold_accuracy(
            y_true, [score(r) for r in parsed], [r.user_id for r in parsed]
        ),
        missing_confidence=sum(r.decision.confidence is None for r in parsed),
        intent=intent_scores(
            y_true, y_pred, [_label(labels, r.sample_id) for r in parsed], pred_intents
        ),
        intent_query_only=intent_scores(
            y_true, y_pred, [_label(labels, r.sample_id, "query") for r in parsed], pred_intents
        ),
        per_user_accuracy={u: sum(v) / len(v) for u, v in sorted(by_user.items())},
        by_stratum=by_stratum(records, strata) if strata else {},
        by_history=by_history(records, history) if history else {},
        by_history_main=by_history(records, history, MAIN_MIN_USER_DAYS) if history else {},
        mean_memory_tokens=sum(r.memory_tokens for r in records) / max(1, len(records)),
        usd=sum(r.usage.cost_usd(DECISION_MODEL) for r in records if not r.from_cache),
    )


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def format_report(rep: RunReport) -> str:
    t, i, q = rep.timing, rep.intent, rep.intent_query_only
    lines = [
        f"condition {rep.condition}: n={rep.n} (parse failures {rep.parse_failures})",
        f"  timing  acc {t.accuracy:.3f}  P {t.precision:.3f}  R {t.recall:.3f}  "
        f"F1 {t.f1:.3f}  false-alarm {t.false_alarm_rate:.3f}  said-yes {t.positive_rate:.3f}",
        f"  ranking  AUROC {_fmt(rep.auroc)}  "
        f"acc at leave-one-user-out threshold {rep.crossfit.accuracy:.3f}"
        + (f"  (confidence missing on {rep.missing_confidence})" if rep.missing_confidence else ""),
        f"  intent  acc {i.accuracy:.3f}  macro-F1 {i.macro_f1:.3f}  (n={i.n} true positives)",
        f"  intent, typed-query labels only  acc {q.accuracy:.3f}  macro-F1 {q.macro_f1:.3f}"
        f"  (n={q.n})",
        f"  memory  {rep.mean_memory_tokens:.0f} tokens/decision   decision cost ${rep.usd:.4f}",
        "  per-user acc  " + "  ".join(f"{u} {a:.2f}" for u, a in rep.per_user_accuracy.items()),
    ]
    for name, st in rep.by_stratum.items():
        lines.append(
            f"  {name:9s} n={st.n} ({st.positives} pos)  acc {st.accuracy:.3f}  "
            f"false-alarm {st.false_alarm_rate:.3f}  AUROC {_fmt(st.auroc)}"
        )
    for title, table in [
        (f"users with >= {MAIN_MIN_USER_DAYS} active days", rep.by_history_main),
        ("all users", rep.by_history),
    ]:
        if not table:
            continue
        lines.append(f"  by active days of history before the decision, {title}:")
        for name, st in table.items():
            sleeps = "n/a" if st.mean_sleeps is None else f"{st.mean_sleeps:.1f}"
            lines.append(
                f"    {name:7s} n={st.n} ({st.positives} pos)  acc {st.accuracy:.3f}  "
                f"false-alarm {st.false_alarm_rate:.3f}  AUROC {_fmt(st.auroc)}  "
                f"mean sleeps {sleeps}"
            )
    return "\n".join(lines)


def read_strata(samples: Path) -> dict[str, str]:
    """sample_id -> stratum, from a samples file (empty if the file is missing)."""
    if not samples.exists():
        return {}
    return {s.sample_id: stratum(s) for s in read_jsonl(samples)}


def read_history(
    samples: Path, data_dir: Path, sleep_gap: timedelta | None = None
) -> dict[str, History]:
    """sample_id -> :class:`History`, from a samples file and the event logs (empty if either
    is missing). Days come from the samples; sleeps and users' total days need the logs.
    ``sleep_gap`` defaults to the runner's."""
    if not samples.exists() or not data_dir.is_dir():
        return {}
    if sleep_gap is None:
        sleep_gap = RunConfig().sleep_gap
    chosen = read_jsonl(samples)
    users = {s.user_id for s in chosen}
    logs = {u: log for u, log in load_all(data_dir).items() if u in users}
    sleeps = {u: sleep_times(log, sleep_gap) for u, log in logs.items()}
    user_days = {u: len(log.days) for u, log in logs.items()}
    return {
        s.sample_id: History(
            days=s.day_index,
            sleeps=bisect.bisect_left(sleeps[s.user_id], s.time),
            user_days=user_days[s.user_id],
        )
        for s in chosen
        if s.user_id in logs
    }


def main(
    run_dir: Annotated[Path, typer.Argument(help="Run directory with decisions.jsonl.")],
    labels: Annotated[Path, typer.Option()] = Path("data/samples/intent_labels.jsonl"),
    samples: Annotated[Path, typer.Option(help="For strata and days of history.")] = Path(
        "data/samples/all.jsonl"
    ),
    data_dir: Annotated[Path, typer.Option(help="Event logs, for sleeps and user days.")] = Path(
        "data/raw"
    ),
) -> None:
    records = read_records(run_dir / "decisions.jsonl")
    rep = summarize(
        records, read_labels(labels), read_strata(samples), read_history(samples, data_dir)
    )
    typer.echo(format_report(rep))


if __name__ == "__main__":
    typer.run(main)
