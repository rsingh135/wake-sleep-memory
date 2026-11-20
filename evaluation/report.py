"""Summarize a run: timing, ranking (AUROC), intent, parse failures, per-user accuracy, cost.

Re-score a finished run (e.g. after relabeling intents) without any API calls:
    uv run python -m evaluation.report runs/a0-pilot
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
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
from evaluation.query_similarity import QuerySimilarity, read_query_similarity
from harness.llm import DECISION_MODEL
from harness.runner import DecisionRecord, read_records
from pab.label_intents import IntentLabel, read_labels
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
    query_similarity: QuerySimilarity | None = None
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


def summarize(
    records: Sequence[DecisionRecord],
    labels: dict[str, IntentLabel],
    strata: dict[str, str] | None = None,
    query_sim: QuerySimilarity | None = None,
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
        query_similarity=query_sim,
        mean_memory_tokens=sum(r.memory_tokens for r in records) / max(1, len(records)),
        usd=sum(r.usage.cost_usd(DECISION_MODEL) for r in records if not r.from_cache),
    )


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _query_line(sim: QuerySimilarity | None) -> str:
    if sim is None or sim.mean is None:
        why = "install the embed extra" if sim is None else "no true positives with a typed query"
        return f"  query similarity  n/a ({why})"
    return (
        f"  query similarity  mean {sim.mean:.3f}  median {sim.median:.3f}  "
        f"(n={sim.n} true positives, {sim.model})"
    )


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
        _query_line(rep.query_similarity),
        f"  memory  {rep.mean_memory_tokens:.0f} tokens/decision   decision cost ${rep.usd:.4f}",
        "  per-user acc  " + "  ".join(f"{u} {a:.2f}" for u, a in rep.per_user_accuracy.items()),
    ]
    for name, st in rep.by_stratum.items():
        lines.append(
            f"  {name:9s} n={st.n} ({st.positives} pos)  acc {st.accuracy:.3f}  "
            f"false-alarm {st.false_alarm_rate:.3f}  AUROC {_fmt(st.auroc)}"
        )
    return "\n".join(lines)


def read_strata(samples: Path) -> dict[str, str]:
    """sample_id -> stratum, from a samples file (empty if the file is missing)."""
    if not samples.exists():
        return {}
    return {s.sample_id: stratum(s) for s in read_jsonl(samples)}


def main(
    run_dir: Annotated[Path, typer.Argument(help="Run directory with decisions.jsonl.")],
    labels: Annotated[Path, typer.Option()] = Path("data/samples/intent_labels.jsonl"),
    samples: Annotated[Path, typer.Option(help="For fresh / in-window strata.")] = Path(
        "data/samples/all.jsonl"
    ),
) -> None:
    records = read_records(run_dir / "decisions.jsonl")
    query_sim = read_query_similarity(records, Path("runs") / "embeddings.sqlite")
    rep = summarize(records, read_labels(labels), read_strata(samples), query_sim)
    typer.echo(format_report(rep))


if __name__ == "__main__":
    typer.run(main)
