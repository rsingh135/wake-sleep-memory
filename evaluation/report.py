"""Summarize a run: timing metrics, intent metrics, parse failures, per-user accuracy, cost."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from evaluation.metrics import BinaryScores, IntentScores, binary_scores, intent_scores
from harness.llm import DECISION_MODEL
from harness.runner import DecisionRecord


class RunReport(BaseModel):
    condition: str
    n: int
    parse_failures: int
    timing: BinaryScores
    intent: IntentScores
    per_user_accuracy: dict[str, float]
    mean_memory_tokens: float
    usd: float


def summarize(records: Sequence[DecisionRecord], labels: dict[str, str]) -> RunReport:
    parsed = [r for r in records if r.decision.need_help is not None]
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
        intent=intent_scores(
            y_true,
            y_pred,
            [labels.get(r.sample_id) for r in parsed],
            [r.decision.intent for r in parsed],
        ),
        per_user_accuracy={u: sum(v) / len(v) for u, v in sorted(by_user.items())},
        mean_memory_tokens=sum(r.memory_tokens for r in records) / max(1, len(records)),
        usd=sum(r.usage.cost_usd(DECISION_MODEL) for r in records if not r.from_cache),
    )


def format_report(rep: RunReport) -> str:
    t, i = rep.timing, rep.intent
    lines = [
        f"condition {rep.condition}: n={rep.n} (parse failures {rep.parse_failures})",
        f"  timing  acc {t.accuracy:.3f}  P {t.precision:.3f}  R {t.recall:.3f}  "
        f"F1 {t.f1:.3f}  false-alarm {t.false_alarm_rate:.3f}  said-yes {t.positive_rate:.3f}",
        f"  intent  acc {i.accuracy:.3f}  macro-F1 {i.macro_f1:.3f}  (n={i.n} true positives)",
        f"  memory  {rep.mean_memory_tokens:.0f} tokens/decision   decision cost ${rep.usd:.4f}",
        "  per-user acc  " + "  ".join(f"{u} {a:.2f}" for u, a in rep.per_user_accuracy.items()),
    ]
    return "\n".join(lines)
