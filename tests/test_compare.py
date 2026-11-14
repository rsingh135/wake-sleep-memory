import pytest

from evaluation.compare import compare, format_comparison
from harness.agent import Decision
from harness.llm import Usage
from harness.runner import DecisionRecord
from pab.label_intents import IntentLabel


def rec(
    sid: str, user: str, truth: bool, said: bool | None, conf: float, intent: str = "Translation"
) -> DecisionRecord:
    return DecisionRecord(
        sample_id=sid,
        user_id=user,
        condition="x",
        need_help_true=truth,
        query_true=None,
        decision=Decision(need_help=said, intent=intent, confidence=conf),
        memory_tokens=0,
        usage=Usage(),
        from_cache=True,
    )


def test_compare_pairs_on_shared_answered_decisions() -> None:
    truth = [True, False, True, False]
    a = [rec(f"s{i}", "u", t, True, 0.6) for i, t in enumerate(truth)]
    b = [rec(f"s{i}", "u", t, t, 0.9 if t else 0.1) for i, t in enumerate(truth)]
    a.append(rec("only-a", "u", True, True, 0.5))
    b.append(rec("unparsed", "u", True, None, 0.5))
    labels = {"s0": IntentLabel(sample_id="s0", intent="Translation", source="query")}
    c = compare(a, b, labels, n_boot=200)
    assert c.n == 4 and c.only_a == 1 and c.only_b == 0
    m = {d.name: d for d in c.metrics}
    assert m["accuracy"].a == 0.5 and m["accuracy"].b == 1.0
    assert m["accuracy"].diff == pytest.approx(0.5)
    assert m["false-alarm rate"].diff == pytest.approx(-1.0)
    assert m["AUROC"].a == 0.5 and m["AUROC"].b == 1.0
    assert m["help hit (yes + right intent)"].a == 1.0
    assert c.per_user == {"u": (4, 0.5, 1.0)}
    assert "McNemar" in format_comparison(c)


def test_compare_identical_runs_has_zero_diff() -> None:
    a = [rec(f"s{i}", f"u{i % 2}", i % 2 == 0, i % 3 == 0, i / 10) for i in range(10)]
    c = compare(a, a, {}, n_boot=100)
    for d in c.metrics:
        assert d.diff in (0.0, None)
    assert c.mcnemar_p == 1.0


def test_compare_rejects_disjoint_runs() -> None:
    with pytest.raises(ValueError):
        compare([rec("a", "u", True, True, 0.5)], [rec("b", "u", True, True, 0.5)], {})
