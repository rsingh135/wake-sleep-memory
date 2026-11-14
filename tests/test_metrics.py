import pytest

from evaluation.metrics import (
    auroc,
    best_threshold,
    binary_scores,
    bootstrap_diff_ci,
    crossfit_threshold_accuracy,
    intent_accuracy,
    intent_scores,
    mcnemar_p,
    paired_bootstrap,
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


def test_auroc_perfect_inverted_and_tied() -> None:
    y = [False, False, True, True]
    assert auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_auroc_matches_pairwise_definition() -> None:
    y = [True, False, True, False, True, False, False]
    s = [0.7, 0.7, 0.4, 0.2, 0.9, 0.5, 0.4]
    pos = [b for t, b in zip(y, s, strict=True) if t]
    neg = [b for t, b in zip(y, s, strict=True) if not t]
    pairwise = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    assert auroc(y, s) == pytest.approx(pairwise)


def test_auroc_undefined_with_one_class() -> None:
    assert auroc([True, True], [0.1, 0.9]) is None


def test_best_threshold_separates_and_prefers_prior_on_ties() -> None:
    assert best_threshold([False, False, True, True], [0.1, 0.3, 0.6, 0.9]) == 0.6
    # Every cut between the classes ties; the one nearest 0.5 wins.
    assert best_threshold([False, True], [0.1, 0.9]) == 0.9
    assert best_threshold([False, True], [0.1, 0.9], prior=0.0) == 0.9
    # All negatives: the best cut says no to everything.
    assert best_threshold([False, False], [0.2, 0.7]) == float("inf")


def test_crossfit_threshold_never_sees_the_scored_group() -> None:
    # Group "a" alone would pick 0.9; it must get the cut fit on "b" (0.6) instead.
    y = [False, True, False, True]
    s = [0.6, 0.9, 0.3, 0.6]
    g = ["a", "a", "b", "b"]
    res = crossfit_threshold_accuracy(y, s, g)
    assert res.thresholds == {"a": 0.6, "b": 0.9}
    # a: 0.6>=0.6 says yes on a negative (wrong), 0.9 yes (right); b: both below 0.9 -> no,
    # right on the negative, wrong on the positive.
    assert res.accuracy == pytest.approx(0.5)


def test_crossfit_single_group_uses_prior() -> None:
    res = crossfit_threshold_accuracy([False, True], [0.4, 0.6], ["u", "u"])
    assert res.thresholds == {"u": 0.5} and res.accuracy == 1.0


def test_paired_bootstrap_brackets_point_and_skips_undefined() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]

    def mean(idx):
        return sum(xs[i] for i in idx) / len(idx)

    point, lo, hi = paired_bootstrap(len(xs), mean, n_boot=200)
    assert point == 2.5 and lo is not None and hi is not None and lo <= point <= hi
    assert paired_bootstrap(3, lambda idx: None) == (None, None, None)
