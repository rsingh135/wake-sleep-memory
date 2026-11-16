"""Scoring for help-timing and intent predictions, plus paired significance tests.

Timing metrics follow ProAgentBench's definitions (accuracy, precision, recall, F1 on
``need_help``), plus the false-alarm rate, which matters for an agent that interrupts people.
Intent is scored like the benchmark: only on true positives (the user needed help and the agent
said so), as exact-match accuracy plus macro-averaged F1 over categories. Implemented from those
definitions, not copied from the benchmark's code.

Thresholded metrics mix two things: how well a condition ranks moments (information) and where
it puts its yes/no cut (bias). AUROC over the agent's confidence measures ranking alone, and
leave-one-group-out threshold accuracy measures accuracy after the cut is re-fit without looking
at the scored decisions.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Sequence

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


class IntentScores(BaseModel):
    n: int
    accuracy: float
    macro_f1: float


def intent_accuracy(true_intents: Sequence[str], pred_intents: Sequence[str]) -> float:
    """Exact-match accuracy over intent categories."""
    if len(true_intents) != len(pred_intents):
        raise ValueError("length mismatch")
    hits = sum(t == p for t, p in zip(true_intents, pred_intents, strict=True))
    return _div(hits, len(true_intents))


def intent_scores(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
    true_intents: Sequence[str | None],
    pred_intents: Sequence[str | None],
) -> IntentScores:
    """Intent accuracy and macro F1 on true positives with both intents present."""
    if not len(y_true) == len(y_pred) == len(true_intents) == len(pred_intents):
        raise ValueError("length mismatch")
    pairs = [
        (ti, pi)
        for t, p, ti, pi in zip(y_true, y_pred, true_intents, pred_intents, strict=True)
        if t and p and ti and pi
    ]
    if not pairs:
        return IntentScores(n=0, accuracy=0.0, macro_f1=0.0)
    truth = [t for t, _ in pairs]
    preds = [p for _, p in pairs]
    f1s = []
    for label in sorted(set(truth) | set(preds)):
        tp = sum(t == label and p == label for t, p in pairs)
        precision = _div(tp, sum(p == label for p in preds))
        recall = _div(tp, sum(t == label for t in truth))
        f1s.append(_div(2 * precision * recall, precision + recall))
    return IntentScores(
        n=len(pairs), accuracy=intent_accuracy(truth, preds), macro_f1=sum(f1s) / len(f1s)
    )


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


def paired_bootstrap(
    n: int,
    stat: Callable[[Sequence[int]], float | None],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Percentile bootstrap for any statistic of paired samples, e.g. a metric difference.

    ``stat`` gets a list of sample indices (with repeats) and returns the statistic for that
    resample, or ``None`` when it is undefined there (those resamples are skipped).
    Returns ``(point, low, high)``.
    """
    if n <= 0:
        raise ValueError("need at least one paired sample")
    point = stat(range(n))
    rng = random.Random(seed)
    boots = sorted(
        v
        for v in (stat([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot))
        if v is not None
    )
    if point is None or not boots:
        return point, None, None
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[min(len(boots) - 1, int((1 - alpha / 2) * len(boots)))]
    return point, lo, hi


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


def auroc(y_true: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Area under the ROC curve (ties count half). ``None`` if either class is absent."""
    if len(y_true) != len(scores):
        raise ValueError("length mismatch")
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if not n_pos or not n_neg:
        return None
    # Mann-Whitney U from average ranks.
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, t in zip(ranks, y_true, strict=True) if t)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def best_threshold(y_true: Sequence[bool], scores: Sequence[float], prior: float = 0.5) -> float:
    """Cut ``score >= t`` that maximizes accuracy; ties go to the cut nearest ``prior``."""
    if not y_true:
        return prior
    candidates = sorted(set(scores)) + [math.inf]
    best: tuple[float, float, float] | None = None  # (accuracy, -distance to prior, t)
    for t in candidates:
        acc = sum((s >= t) == y for y, s in zip(y_true, scores, strict=True)) / len(y_true)
        key = (acc, -abs(t - prior), t)
        if best is None or key > best:
            best = key
    assert best is not None
    return best[2]


class ThresholdScores(BaseModel):
    accuracy: float
    thresholds: dict[str, float]


def crossfit_threshold_accuracy(
    y_true: Sequence[bool],
    scores: Sequence[float],
    groups: Sequence[Hashable],
    prior: float = 0.5,
) -> ThresholdScores:
    """Accuracy when each group's cut is fit on all *other* groups (leave-one-group-out).

    With a single group there is nothing to fit on, so the nominal ``prior`` cut is used.
    """
    if not len(y_true) == len(scores) == len(groups):
        raise ValueError("length mismatch")
    if not y_true:
        return ThresholdScores(accuracy=0.0, thresholds={})
    keys = sorted(set(groups), key=str)
    thresholds: dict[str, float] = {}
    correct = 0
    for g in keys:
        train = [(y, s) for y, s, h in zip(y_true, scores, groups, strict=True) if h != g]
        t = best_threshold([y for y, _ in train], [s for _, s in train], prior) if train else prior
        thresholds[str(g)] = t
        correct += sum(
            (s >= t) == y for y, s, h in zip(y_true, scores, groups, strict=True) if h == g
        )
    return ThresholdScores(accuracy=correct / len(y_true), thresholds=thresholds)
