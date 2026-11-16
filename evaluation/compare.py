"""Compare two runs on the decisions they share, with paired confidence intervals.

Every difference is ``B - A`` (A is the first run, usually the baseline). Intervals come from a
paired bootstrap over decisions; accuracy also gets an exact McNemar test. Resampling is over
decisions, not users, so intervals are somewhat optimistic when decisions within a user are
correlated; the per-user table shows whether a gain is broad or carried by one user.

    uv run python -m evaluation.compare runs/a0-pilot runs/recency-pilot
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from evaluation.metrics import (
    auroc,
    binary_scores,
    crossfit_threshold_accuracy,
    mcnemar_p,
    paired_bootstrap,
)
from evaluation.report import read_strata, score
from harness.runner import DecisionRecord, read_records
from pab.label_intents import IntentLabel, read_labels


class MetricDiff(BaseModel):
    name: str
    a: float | None
    b: float | None
    diff: float | None
    low: float | None
    high: float | None


class Comparison(BaseModel):
    name_a: str
    name_b: str
    n: int
    only_a: int
    only_b: int
    metrics: list[MetricDiff]
    mcnemar_p: float
    per_user: dict[str, tuple[int, float, float]]  # user -> (n, acc A, acc B)


class _Paired(BaseModel):
    """Aligned arrays for the decisions both runs answered."""

    y: list[bool]
    users: list[str]
    pred_a: list[bool]
    pred_b: list[bool]
    score_a: list[float]
    score_b: list[float]
    hit_a: list[bool | None]  # help hit: said yes with the right intent (labeled positives)
    hit_b: list[bool | None]


def _help_hit(r: DecisionRecord, labels: dict[str, IntentLabel]) -> bool | None:
    lab = labels.get(r.sample_id)
    if not r.need_help_true or lab is None:
        return None
    return bool(r.decision.need_help) and r.decision.intent == lab.intent


def _pair(
    a: Sequence[DecisionRecord], b: Sequence[DecisionRecord], labels: dict[str, IntentLabel]
) -> tuple[_Paired, int, int]:
    ok_a = {r.sample_id: r for r in a if r.decision.need_help is not None}
    ok_b = {r.sample_id: r for r in b if r.decision.need_help is not None}
    shared = sorted(ok_a.keys() & ok_b.keys())
    ra = [ok_a[i] for i in shared]
    rb = [ok_b[i] for i in shared]
    paired = _Paired(
        y=[r.need_help_true for r in ra],
        users=[r.user_id for r in ra],
        pred_a=[bool(r.decision.need_help) for r in ra],
        pred_b=[bool(r.decision.need_help) for r in rb],
        score_a=[score(r) for r in ra],
        score_b=[score(r) for r in rb],
        hit_a=[_help_hit(r, labels) for r in ra],
        hit_b=[_help_hit(r, labels) for r in rb],
    )
    return paired, len(ok_a.keys() - ok_b.keys()), len(ok_b.keys() - ok_a.keys())


Metric = Callable[[_Paired, Sequence[int], str], float | None]


def _pick(xs: Sequence, idx: Sequence[int]) -> list:
    return [xs[i] for i in idx]


def _timing(attr: str) -> Metric:
    def f(p: _Paired, idx: Sequence[int], side: str) -> float | None:
        pred = p.pred_a if side == "a" else p.pred_b
        return getattr(binary_scores(_pick(p.y, idx), _pick(pred, idx)), attr)

    return f


def _auroc(p: _Paired, idx: Sequence[int], side: str) -> float | None:
    return auroc(_pick(p.y, idx), _pick(p.score_a if side == "a" else p.score_b, idx))


def _louo(p: _Paired, idx: Sequence[int], side: str) -> float | None:
    s = p.score_a if side == "a" else p.score_b
    return crossfit_threshold_accuracy(_pick(p.y, idx), _pick(s, idx), _pick(p.users, idx)).accuracy


def _hit_rate(p: _Paired, idx: Sequence[int], side: str) -> float | None:
    hits = [h for h in _pick(p.hit_a if side == "a" else p.hit_b, idx) if h is not None]
    return sum(hits) / len(hits) if hits else None


METRICS: dict[str, Metric] = {
    "accuracy": _timing("accuracy"),
    "F1": _timing("f1"),
    "false-alarm rate": _timing("false_alarm_rate"),
    "said-yes rate": _timing("positive_rate"),
    "AUROC": _auroc,
    "acc, LOUO threshold": _louo,
    "help hit (yes + right intent)": _hit_rate,
}


def compare(
    a: Sequence[DecisionRecord],
    b: Sequence[DecisionRecord],
    labels: dict[str, IntentLabel],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    name_a: str = "",
    name_b: str = "",
) -> Comparison:
    p, only_a, only_b = _pair(a, b, labels)
    if not p.y:
        raise ValueError("the two runs share no answered decisions")
    n = len(p.y)

    diffs = []
    for name, metric in METRICS.items():

        def delta(idx: Sequence[int], metric: Metric = metric) -> float | None:
            va, vb = metric(p, idx, "a"), metric(p, idx, "b")
            return None if va is None or vb is None else vb - va

        everything = range(n)
        d, lo, hi = paired_bootstrap(n, delta, n_boot=n_boot, seed=seed)
        diffs.append(
            MetricDiff(
                name=name,
                a=metric(p, everything, "a"),
                b=metric(p, everything, "b"),
                diff=d,
                low=lo,
                high=hi,
            )
        )

    correct_a = [t == q for t, q in zip(p.y, p.pred_a, strict=True)]
    correct_b = [t == q for t, q in zip(p.y, p.pred_b, strict=True)]
    by_user: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(p.users):
        by_user[u].append(i)
    per_user = {
        u: (
            len(idx),
            sum(correct_a[i] for i in idx) / len(idx),
            sum(correct_b[i] for i in idx) / len(idx),
        )
        for u, idx in sorted(by_user.items())
    }
    return Comparison(
        name_a=name_a or a[0].condition,
        name_b=name_b or b[0].condition,
        n=n,
        only_a=only_a,
        only_b=only_b,
        metrics=diffs,
        mcnemar_p=mcnemar_p(correct_a, correct_b),
        per_user=per_user,
    )


def _f(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def format_comparison(c: Comparison, per_user: bool = True) -> str:
    lines = [
        f"{c.name_b} vs {c.name_a}: n={c.n} shared decisions"
        + (f" (only in A: {c.only_a}, only in B: {c.only_b})" if c.only_a or c.only_b else ""),
        f"  {'metric':32s} {'A':>7s} {'B':>7s} {'B-A':>7s}  95% CI",
    ]
    for m in c.metrics:
        ci = f"[{_f(m.low, True)}, {_f(m.high, True)}]"
        lines.append(f"  {m.name:32s} {_f(m.a):>7s} {_f(m.b):>7s} {_f(m.diff, True):>7s}  {ci}")
    lines.append(f"  McNemar p (accuracy) {c.mcnemar_p:.3f}")
    if not per_user:
        return "\n".join(lines)
    lines.append("  per-user acc (n, A, B, B-A):")
    for u, (k, acc_a, acc_b) in c.per_user.items():
        lines.append(f"    {u}  {k:4d}  {acc_a:.2f}  {acc_b:.2f}  {acc_b - acc_a:+.2f}")
    return "\n".join(lines)


def main(
    run_a: Annotated[Path, typer.Argument(help="Baseline run directory.")],
    run_b: Annotated[Path, typer.Argument(help="Run directory to compare against it.")],
    labels: Annotated[Path, typer.Option()] = Path("data/samples/intent_labels.jsonl"),
    samples: Annotated[Path, typer.Option(help="For fresh / in-window strata.")] = Path(
        "data/samples/all.jsonl"
    ),
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples.")] = 1000,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    a = read_records(run_a / "decisions.jsonl")
    b = read_records(run_b / "decisions.jsonl")
    lab = read_labels(labels)
    c = compare(a, b, lab, n_boot=n_boot, seed=seed, name_a=run_a.name, name_b=run_b.name)
    typer.echo(format_comparison(c))
    strata = read_strata(samples)
    for name in sorted(set(strata.values()) - {"unknown"}):
        sa = [r for r in a if strata.get(r.sample_id) == name]
        sb = [r for r in b if strata.get(r.sample_id) == name]
        try:
            sc = compare(sa, sb, lab, n_boot=n_boot, seed=seed, name_a=c.name_a, name_b=c.name_b)
        except ValueError:
            continue
        typer.echo(f"\n[{name} decisions]")
        typer.echo(format_comparison(sc, per_user=False))


if __name__ == "__main__":
    typer.run(main)
