"""Scoring for help-timing and intent predictions, plus paired significance tests.

Timing metrics follow ProAgentBench's definitions (accuracy, precision, recall, F1 on
``need_help``), plus the false-alarm rate, which matters for an agent that interrupts people.
Implemented from the definitions, not copied from the benchmark's code.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from pydantic import BaseModel


class BinaryScores(BaseModel):
    n: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    false_alarm_rate: float
    positive_rate: float


def _div(num: float, den: float) -> float:
    return num / den if den else 0.0


def binary_scores(y_true: Sequence[bool], y_pred: Sequence[bool]) -> BinaryScores:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    tp = sum(t and p for t, p in zip(y_true, y_pred, strict=True))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred, strict=True))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred, strict=True))
    tn = len(y_true) - tp - fp - fn
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    return BinaryScores(
        n=len(y_true),
        accuracy=_div(tp + tn, len(y_true)),
        precision=precision,
        recall=recall,
        f1=_div(2 * precision * recall, precision + recall),
        false_alarm_rate=_div(fp, fp + tn),
        positive_rate=_div(tp + fp, len(y_true)),
    )


def intent_accuracy(true_intents: Sequence[str], pred_intents: Sequence[str]) -> float:
    """Exact-match accuracy over intent categories (computed on positives only by callers)."""
    if len(true_intents) != len(pred_intents):
        raise ValueError("length mismatch")
    hits = sum(t == p for t, p in zip(true_intents, pred_intents, strict=True))
    return _div(hits, len(true_intents))


def bootstrap_diff_ci(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for accuracy(A) - accuracy(B) over the same samples.

    Returns ``(diff, low, high)``.
    """
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("need equal-length, non-empty paired results")
    n = len(correct_a)
    deltas = [int(a) - int(b) for a, b in zip(correct_a, correct_b, strict=True)]
    rng = random.Random(seed)
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(deltas) / n, lo, hi


def mcnemar_p(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test p-value on paired correctness."""
    if len(correct_a) != len(correct_b):
        raise ValueError("length mismatch")
    b = sum(a and not o for a, o in zip(correct_a, correct_b, strict=True))
    c = sum(o and not a for a, o in zip(correct_a, correct_b, strict=True))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
