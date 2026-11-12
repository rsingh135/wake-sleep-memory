import pytest

from evaluation.metrics import (
    binary_scores,
    bootstrap_diff_ci,
    intent_accuracy,
    intent_scores,
    mcnemar_p,
)


def test_binary_scores_hand_computed() -> None:
    y_true = [True, True, True, False, False, False, False, True]
    y_pred = [True, True, False, True, False, False, False, False]
    s = binary_scores(y_true, y_pred)  # tp=2 fp=1 fn=2 tn=3
    assert s.accuracy == pytest.approx(5 / 8)
    assert s.precision == pytest.approx(2 / 3)
    assert s.recall == pytest.approx(2 / 4)
    assert s.f1 == pytest.approx(2 * (2 / 3) * 0.5 / ((2 / 3) + 0.5))
    assert s.false_alarm_rate == pytest.approx(1 / 4)
    assert s.positive_rate == pytest.approx(3 / 8)


def test_always_yes_baseline_on_balanced_set() -> None:
    y_true = [True, False] * 50
    s = binary_scores(y_true, [True] * 100)
    assert s.accuracy == 0.5
    assert s.recall == 1.0
    assert s.false_alarm_rate == 1.0
    assert s.f1 == pytest.approx(2 / 3)


def test_degenerate_never_yes_has_zero_f1() -> None:
    s = binary_scores([True, False], [False, False])
    assert s.precision == 0.0 and s.f1 == 0.0


def test_intent_accuracy() -> None:
    assert intent_accuracy(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2 / 3)


def test_mcnemar_identical_and_lopsided() -> None:
    same = [True, False, True]
    assert mcnemar_p(same, same) == 1.0
    a = [True] * 20
    b = [False] * 20
    assert mcnemar_p(a, b) < 1e-4


def test_bootstrap_ci_contains_true_diff() -> None:
    a = [True] * 60 + [False] * 40
    b = [True] * 50 + [False] * 50
    diff, lo, hi = bootstrap_diff_ci(a, b, n_boot=500)
    assert diff == pytest.approx(0.10)
    assert lo <= diff <= hi


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        binary_scores([True], [True, False])


def test_intent_scores_only_count_true_positives() -> None:
    y_true = [True, True, True, False]
    y_pred = [True, True, False, True]
    true_i = ["Translation", "Coding & Programming", "Translation", None]
    pred_i = ["Translation", "Translation", "Translation", "Translation"]
    s = intent_scores(y_true, y_pred, true_i, pred_i)
    assert s.n == 2  # the missed positive and the false alarm are excluded
    assert s.accuracy == pytest.approx(0.5)
    # Translation: P=1/2, R=1, F1=2/3; Coding: F1=0
    assert s.macro_f1 == pytest.approx((2 / 3 + 0) / 2)
