import dataclasses
import json
from pathlib import Path

import pytest

from longmemeval.conditions import (
    CONDITIONS,
    OPTICAL_QUOTE_COST,
    QuoteImages,
    newest_that_fit,
)
from longmemeval.judge import Judged, judge, judge_prompt, parse_verdict, rule_for, summarize
from longmemeval.loader import (
    QUESTION_TYPES,
    Instance,
    fingerprint,
    load,
    parse_instance,
    split,
    subsample,
)
from longmemeval.run import answer, build_prompt, read_answers, run, write_answers
from memory.base import approx_tokens
from tests.fakes import FakeLLM


def raw(qid: str = "q1", qtype: str = "multi-session", answer: object = "blue") -> dict:
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": "What colour is my bike?",
        "answer": answer,
        "question_date": "2023/05/30 (Tue) 23:40",
        # Deliberately out of order, as in the oracle file.
        "haystack_session_ids": ["late", "early", "middle"],
        "haystack_dates": [
            "2023/05/29 (Mon) 10:00",
            "2023/05/01 (Mon) 09:00",
            "2023/05/20 (Sat) 12:30",
        ],
        "haystack_sessions": [
            [{"role": "user", "content": "late talk", "has_answer": False}],
            [
                {"role": "user", "content": "my bike is blue", "has_answer": True},
                {"role": "assistant", "content": "noted"},
            ],
            [{"role": "user", "content": "middle talk", "has_answer": False}],
        ],
        "answer_session_ids": ["early"],
    }


def instance(**kw: object) -> Instance:
    return parse_instance(raw(**kw))  # type: ignore[arg-type]


def test_parse_sorts_sessions_and_reads_dates() -> None:
    inst = instance()
    assert [s.id for s in inst.sessions] == ["early", "middle", "late"]
    assert inst.question_date.isoformat() == "2023-05-30T23:40:00"
    assert inst.sessions[0].turns[0].has_answer
    assert not inst.sessions[0].turns[1].has_answer  # the field may be missing
    assert not inst.abstention


def test_numeric_answers_become_text_and_abstention_is_the_id_suffix() -> None:
    assert instance(answer=3).answer == "3"
    assert instance(qid="q1_abs").abstention


def test_load_reads_a_file(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    path.write_text(json.dumps([raw("a"), raw("b")]))
    assert [i.question_id for i in load(path)] == ["a", "b"]


def test_subsample_keeps_every_type_and_is_deterministic() -> None:
    pool = [instance(qid=f"{t}-{k}", qtype=t) for t in QUESTION_TYPES for k in range(10)]
    chosen = subsample(pool, 12)
    assert {i.question_type for i in chosen} == set(QUESTION_TYPES)
    assert len(chosen) == 12
    assert fingerprint(chosen) == fingerprint(subsample(pool[::-1], 12))
    assert subsample(pool, 0) == pool


def test_full_history_drops_the_oldest_sessions_first() -> None:
    inst = instance()
    assert [s.id for s in newest_that_fit(inst.sessions, 10**6)] == ["early", "middle", "late"]
    budget = sum(approx_tokens(s.render()) + 2 for s in inst.sessions[1:])
    assert [s.id for s in newest_that_fit(inst.sessions, budget)] == ["middle", "late"]
    assert [s.id for s in newest_that_fit(inst.sessions, budget - 1)] == ["late"]
    assert newest_that_fit(inst.sessions, 1) == []
    text = CONDITIONS["full"](None, "m", 0).history(inst, budget)
    assert "late talk" in text and "my bike is blue" not in text


def test_evidence_and_none_conditions() -> None:
    inst = instance()
    evidence = CONDITIONS["evidence"](None, "m", 0).history(inst, 10**6)
    assert "my bike is blue" in evidence and "late talk" not in evidence
    assert CONDITIONS["none"](None, "m", 0).history(inst, 10**6) == ""


def test_answer_prompt_carries_history_date_and_question() -> None:
    llm = FakeLLM("It is blue.")
    inst = instance()
    out = answer(llm, inst, CONDITIONS["full"](None, "m", 0), model="m", history_budget=10**6)
    assert out.hypothesis == "It is blue."
    assert out.history_tokens > 0
    prompt = llm.prompts[0]
    assert prompt.index("my bike is blue") < prompt.index("late talk")
    assert "2023-05-30" in prompt and inst.question in prompt
    assert "(none)" in build_prompt(inst, "")


def test_run_round_trips_answers_in_the_benchmark_format(tmp_path: Path) -> None:
    answers = run(
        FakeLLM("blue"),
        [instance(qid="a"), instance(qid="b")],
        CONDITIONS["none"](None, "m", 0),
        model="m",
        history_budget=100,
    )
    path = tmp_path / "answers.jsonl"
    write_answers(answers, path)
    assert read_answers(path) == answers
    first = json.loads(path.read_text().splitlines()[0])
    assert first["question_id"] == "a" and first["hypothesis"] == "blue"


def test_answer_and_run_pass_the_reasoning_effort_to_the_model() -> None:
    llm = FakeLLM("blue")
    none = CONDITIONS["none"](None, "m", 0)
    answer(llm, instance(), none, model="m", history_budget=1, effort="minimal")
    run(llm, [instance(qid="a")], none, model="m", history_budget=1, effort="low")
    answer(llm, instance(), none, model="m", history_budget=1)
    print("efforts seen by the model:", llm.efforts)
    assert llm.efforts == ["minimal", "low", None]


def _tagged(qids: str | list[str]) -> list[Instance]:
    """Instances whose question names their id, so a fake model can tell them apart."""
    return [
        instance(qid=q).model_copy(update={"question": f"What colour is my bike? [{q}]"})
        for q in qids
    ]


class _FlakyLLM(FakeLLM):
    """Answers "blue", except for the questions in ``fail`` (from :func:`_tagged`), which
    raise. Each call first notes how many answers ``watch`` holds at that moment."""

    def __init__(self, watch: Path, fail: dict[str, BaseException] | None = None) -> None:
        super().__init__("blue")
        self.watch = watch
        self.fail = fail or {}
        self.on_disk: list[int] = []

    def complete(self, *, prompt: str, **kwargs: object):  # type: ignore[override]
        self.on_disk.append(len(read_answers(self.watch)) if self.watch.exists() else 0)
        for qid, error in self.fail.items():
            if f"[{qid}]" in prompt:
                raise error
        return super().complete(prompt=prompt, **kwargs)  # type: ignore[arg-type]


def _ids(path: Path) -> list[str]:
    return [a.question_id for a in read_answers(path)]


def test_run_writes_each_answer_as_soon_as_it_is_ready(tmp_path: Path) -> None:
    from longmemeval.run import partial_path

    out = tmp_path / "run" / "answers.jsonl"
    llm = _FlakyLLM(partial_path(out))
    qids = ["a", "b", "c", "d"]
    answers = run(
        llm,
        _tagged(qids),
        CONDITIONS["none"](None, "m", 0),
        model="m",
        history_budget=1,
        workers=1,
        out=out,
    )
    print("answers in the partial file as each call started:", llm.on_disk)
    assert llm.on_disk == [0, 1, 2, 3]
    assert _ids(out) == qids and read_answers(out) == answers
    assert not partial_path(out).exists()  # done: only the complete file is left
    assert sorted(p.name for p in out.parent.iterdir()) == ["answers.jsonl"]


def test_run_keeps_going_past_a_failed_question_and_saves_the_rest(tmp_path: Path) -> None:
    from longmemeval.run import IncompleteRunError, partial_path

    out = tmp_path / "answers.jsonl"
    down = ConnectionError("endpoint went away")
    llm = _FlakyLLM(partial_path(out), fail={"b": down, "d": down})
    with pytest.raises(IncompleteRunError, match="2 of 5 questions failed") as raised:
        run(
            llm,
            _tagged("abcde"),
            CONDITIONS["none"](None, "m", 0),
            model="m",
            history_budget=1,
            workers=3,
            out=out,
        )
    error = raised.value
    saved = _ids(partial_path(out))
    print(f"{error}; partial file holds {saved}; cause {error.__cause__!r}")
    assert sorted(error.failures) == ["b", "d"] and error.answered == 3
    assert error.__cause__ is down
    assert saved == ["a", "c", "e"]  # question order, whatever order they finished in
    assert not out.exists()  # never a file a judge would take for a whole run


def test_run_interrupted_keeps_the_answers_already_written(tmp_path: Path) -> None:
    """An interrupt raised by a question (as a real Ctrl-C would be in a one-thread run)."""
    from longmemeval.run import partial_path

    out = tmp_path / "answers.jsonl"
    llm = _FlakyLLM(partial_path(out), fail={"c": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        run(
            llm,
            _tagged("abcdef"),
            CONDITIONS["none"](None, "m", 0),
            model="m",
            history_budget=1,
            workers=1,
            out=out,
        )
    saved = _ids(partial_path(out))
    print(f"interrupted at c, 3rd of 6; {len(llm.on_disk)} calls made; saved {saved}")
    # One worker: a and b were saved before c started. At most the question the worker took
    # up while c's interrupt reached the main thread also ran; the rest were dropped.
    assert saved[:2] == ["a", "b"] and "c" not in saved
    assert len(llm.on_disk) <= 4
    assert not out.exists()


def test_main_failed_rerun_leaves_the_complete_run_and_names_failures(
    tmp_path, monkeypatch, capsys
) -> None:
    import longmemeval.run as run_mod
    from longmemeval.run import IncompleteRunError, partial_path

    data = tmp_path / "data"
    data.mkdir()
    rows = [{**raw(q), "question": f"What colour is my bike? [{q}]"} for q in "ab"]
    (data / "longmemeval_s_cleaned.json").write_text(json.dumps(rows))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "r" / "answers.jsonl"
    args = dict(name="r", workers=1, data_dir=data, history_budget=10)

    monkeypatch.setattr(run_mod, "default_llm", lambda: FakeLLM("blue"))
    run_mod.main(model="glm", effort="minimal", **args)
    complete = out.read_text()
    config = (out.parent / "config.json").read_text()

    flaky = _FlakyLLM(partial_path(out), fail={"b": ConnectionError("endpoint went away")})
    monkeypatch.setattr(run_mod, "default_llm", lambda: flaky)
    capsys.readouterr()
    with pytest.raises(IncompleteRunError):
        run_mod.main(model="glm", effort="max", **args)
    err = capsys.readouterr().err
    print("stderr of the failed rerun:", err)
    assert out.read_text() == complete and (out.parent / "config.json").read_text() == config
    assert _ids(partial_path(out)) == ["a"]
    assert "1 finished answers are in" in err and "answers.partial.jsonl" in err
    assert "Failed: b. Rerun the same command" in err


def _write_run(run_dir: Path, qids: list[str], hypothesis: str = "blue") -> dict[str, Instance]:
    instances = {q: instance(qid=q) for q in qids}
    answers = run(
        FakeLLM(hypothesis),
        list(instances.values()),
        CONDITIONS["none"](None, "m", 0),
        model="m",
        history_budget=1,
    )
    write_answers(answers, run_dir / "answers.jsonl")
    return instances


def _write_verdicts(path: Path, replies: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps({"question_id": q, "reply": r}) + "\n" for q, r in replies.items())
    )


def test_external_judge_exports_our_prompts_in_batches(tmp_path: Path) -> None:
    from longmemeval.judge import SYSTEM
    from longmemeval.judge_external import export_batches

    instances = _write_run(tmp_path, ["a", "b", "c_abs"])
    batches = export_batches(tmp_path, instances, batch_size=2)
    print("batches:", [p.name for p in batches])
    assert [p.name for p in batches] == ["batch-000.jsonl", "batch-001.jsonl"]
    rows = [json.loads(line) for p in batches for line in p.read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ["a", "b", "c_abs"]
    assert rows[2]["prompt"] == judge_prompt(instances["c_abs"], "blue")
    assert (tmp_path / "judge" / "SYSTEM.txt").read_text() == SYSTEM
    # A smaller re-export leaves no stale batch behind.
    assert len(export_batches(tmp_path, instances, batch_size=3)) == 1
    assert sorted(p.name for p in (tmp_path / "judge").glob("batch-*.jsonl")) == ["batch-000.jsonl"]


def test_external_judge_scores_replies_with_our_verdict_rule(tmp_path: Path) -> None:
    from longmemeval.judge_external import export_batches, score_run

    instances = _write_run(tmp_path, ["a", "b", "c_abs"])
    export_batches(tmp_path, instances, batch_size=2)
    judge_dir = tmp_path / "judge"
    _write_verdicts(judge_dir / "batch-000.verdicts.jsonl", {"a": "Matches.\nyes", "b": "no"})
    _write_verdicts(judge_dir / "batch-001.verdicts.jsonl", {"c_abs": "unsure"})
    report = score_run(tmp_path, instances, judge_label="opus-medium")
    scores = json.loads((tmp_path / "scores.json").read_text())
    judged = [json.loads(line) for line in (tmp_path / "judged.jsonl").read_text().splitlines()]
    print("scores.json:", scores)
    assert scores["judge_model"] == "opus-medium"
    assert [j["correct"] for j in judged] == [True, False, None]
    assert report.overall.n == 3 and report.unusable_verdicts == 1


@pytest.mark.parametrize(
    ("replies", "problem"),
    [
        ({"a": "yes"}, "no verdict for 1"),
        ({"a": "yes", "zzz": "yes"}, "does not answer the questions of batch-000.jsonl"),
    ],
)
def test_external_judge_refuses_verdicts_that_do_not_match_the_run(
    tmp_path: Path, replies: dict[str, str], problem: str
) -> None:
    from longmemeval.judge_external import VerdictMismatchError, export_batches, score_run

    instances = _write_run(tmp_path, ["a", "b"])
    export_batches(tmp_path, instances, batch_size=1)
    _write_verdicts(tmp_path / "judge" / "batch-000.verdicts.jsonl", replies)
    with pytest.raises(VerdictMismatchError, match=problem):
        score_run(tmp_path, instances, judge_label="j")
    assert not (tmp_path / "scores.json").exists()


def test_external_judge_refuses_a_question_judged_twice(tmp_path: Path) -> None:
    from longmemeval.judge_external import VerdictMismatchError, export_batches, score_run

    instances = _write_run(tmp_path, ["a"])
    export_batches(tmp_path, instances, batch_size=1)
    judge_dir = tmp_path / "judge"
    # A hand-made second batch repeating the question.
    (judge_dir / "batch-001.jsonl").write_text((judge_dir / "batch-000.jsonl").read_text())
    _write_verdicts(judge_dir / "batch-000.verdicts.jsonl", {"a": "yes"})
    _write_verdicts(judge_dir / "batch-001.verdicts.jsonl", {"a": "no"})
    with pytest.raises(VerdictMismatchError, match="judged twice"):
        score_run(tmp_path, instances, judge_label="j")


def test_external_judge_refuses_verdicts_without_their_batch(tmp_path: Path) -> None:
    from longmemeval.judge_external import VerdictMismatchError, score_run

    instances = _write_run(tmp_path, ["a"])
    _write_verdicts(tmp_path / "judge" / "batch-000.verdicts.jsonl", {"a": "yes"})
    with pytest.raises(VerdictMismatchError, match="has no batch-000.jsonl"):
        score_run(tmp_path, instances, judge_label="j")


def test_external_judge_export_drops_verdicts_of_the_previous_export(tmp_path: Path) -> None:
    from longmemeval.judge_external import export_batches

    instances = _write_run(tmp_path, ["a", "b"])
    _write_verdicts(tmp_path / "judge" / "batch-000.verdicts.jsonl", {"a": "yes", "b": "no"})
    export_batches(tmp_path, instances, batch_size=2)
    assert sorted(p.name for p in (tmp_path / "judge").iterdir()) == [
        "SYSTEM.txt",
        "batch-000.jsonl",
    ]


def test_external_judge_refuses_verdicts_for_answers_that_changed(tmp_path: Path) -> None:
    from longmemeval.judge_external import VerdictMismatchError, export_batches, score_run

    instances = _write_run(tmp_path, ["a", "b"])
    export_batches(tmp_path, instances, batch_size=2)
    _write_verdicts(tmp_path / "judge" / "batch-000.verdicts.jsonl", {"a": "yes", "b": "no"})
    _write_run(tmp_path, ["a", "b"], hypothesis="red")  # the run is answered again
    with pytest.raises(VerdictMismatchError, match="batch-000.jsonl.*re-export"):
        score_run(tmp_path, instances, judge_label="j")


def test_external_judge_refuses_verdicts_out_of_step_with_their_batch(tmp_path: Path) -> None:
    from longmemeval.judge_external import VerdictMismatchError, export_batches, score_run

    instances = _write_run(tmp_path, ["a", "b"])
    export_batches(tmp_path, instances, batch_size=2)
    _write_verdicts(tmp_path / "judge" / "batch-000.verdicts.jsonl", {"b": "no", "a": "yes"})
    with pytest.raises(
        VerdictMismatchError, match="does not answer the questions of batch-000.jsonl"
    ):
        score_run(tmp_path, instances, judge_label="j")


def test_external_judge_refuses_answers_it_cannot_grade(tmp_path: Path) -> None:
    from longmemeval.judge_external import VerdictMismatchError, export_batches

    instances = _write_run(tmp_path, ["a", "b"])
    with pytest.raises(VerdictMismatchError, match="not questions of this variant"):
        export_batches(tmp_path, {"a": instances["a"]}, batch_size=2)
    answers = (tmp_path / "answers.jsonl").read_text().splitlines()
    (tmp_path / "answers.jsonl").write_text("\n".join([answers[0], answers[0]]) + "\n")
    with pytest.raises(VerdictMismatchError, match="answered more than once"):
        export_batches(tmp_path, instances, batch_size=2)


def test_run_records_effort_answer_room_and_tier_in_config(tmp_path, monkeypatch) -> None:
    import longmemeval.run as run_mod
    from harness.llm import OPENAI_COMPAT_TIER

    data = tmp_path / "data"
    data.mkdir()
    (data / "longmemeval_s_cleaned.json").write_text(json.dumps([raw("a"), raw("b")]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(OPENAI_COMPAT_TIER, "flex")
    llm = FakeLLM("blue")
    monkeypatch.setattr(run_mod, "default_llm", lambda: llm)
    args = dict(
        condition="none",
        variant="s",
        split_name="dev",
        final=False,
        n=0,
        history_budget=10,
        store_budget=4000,
        data_dir=data,
        workers=1,
    )
    run_mod.main(name="open", model="glm", effort="max", max_tokens=2048, **args)
    run_mod.main(name="claude", model="claude-haiku-5-5", effort=None, max_tokens=1024, **args)
    open_cfg = json.loads((tmp_path / "runs" / "open" / "config.json").read_text())
    claude_cfg = json.loads((tmp_path / "runs" / "claude" / "config.json").read_text())
    print("config.json (open model):", open_cfg)
    assert (open_cfg["effort"], open_cfg["max_tokens"], open_cfg["service_tier"]) == (
        "max",
        2048,
        "flex",
    )
    assert claude_cfg["service_tier"] is None  # the tier is an open-endpoint setting
    assert llm.efforts == ["max", "max", None, None]


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("yes", True),
        ("Yes.", True),
        ("**no**", False),
        ("The sum is 87, as in the reference.\n\nyes", True),
        ("It mentions yes in passing.\nno", False),
        ("No, but yes in part", None),
        ("The response begins with", None),
        ("", None),
    ],
)
def test_parse_verdict_is_strict(reply: str, verdict: bool | None) -> None:
    assert parse_verdict(reply) is verdict


def test_grading_rule_depends_on_type_and_abstention() -> None:
    rules = {rule_for(instance(qtype=t)) for t in QUESTION_TYPES}
    assert len(rules) == 4  # three types share the plain rule
    assert "off-by-one" in rule_for(instance(qtype="temporal-reasoning"))
    held = instance(qid="q_abs", qtype="temporal-reasoning")
    assert "cannot be answered" in rule_for(held)
    assert "blue" in judge_prompt(instance(), "it is blue")
    with pytest.raises(ValueError):
        rule_for(instance(qtype="new-type"))


def test_judge_and_summary() -> None:
    inst = instance()
    ans = answer(
        FakeLLM("blue"), inst, CONDITIONS["none"](None, "m", 0), model="m", history_budget=1
    )
    assert judge(FakeLLM("yes"), inst, ans, model="j").correct is True
    assert judge(FakeLLM("unsure"), inst, ans, model="j").correct is None

    def j(qid: str, qtype: str, correct: bool | None) -> Judged:
        return Judged(
            question_id=qid, question_type=qtype, abstention=qid.endswith("_abs"), correct=correct
        )

    rep = summarize(
        [
            j("a", "multi-session", True),
            j("b", "multi-session", False),
            j("c_abs", "knowledge-update", True),
            j("d", "knowledge-update", None),
        ]
    )
    assert rep.overall.accuracy == 0.5 and rep.overall.n == 4
    assert rep.by_type["multi-session"].accuracy == 0.5
    assert rep.by_type["knowledge-update"].n == 2  # abstention counts inside its type
    assert rep.abstention is not None and rep.abstention.accuracy == 1.0
    assert rep.answerable is not None and rep.answerable.n == 3
    assert rep.unusable_verdicts == 1
    assert rep.overall.low <= rep.overall.accuracy <= rep.overall.high


def test_split_is_a_fixed_partition() -> None:
    pool = [instance(qid=f"{t}-{k:02d}", qtype=t) for t in QUESTION_TYPES for k in range(50)]
    dev, test = split(pool, "dev"), split(pool, "test")
    assert len(dev) == 150 and len(test) == 150
    assert not {i.question_id for i in dev} & {i.question_id for i in test}
    assert fingerprint(dev) == fingerprint(split(pool[::-1], "dev"))
    assert split(pool, "all") == pool
    with pytest.raises(ValueError):
        split(pool, "train")


class _NoteTaker:
    """An LLM that files the first new line of each batch as one memory."""

    def __init__(self) -> None:
        self.models: list[str] = []
        self.systems: list[str] = []
        self.prompts: list[str] = []

    def complete(self, *, model: str, system: str, prompt: str, **_: object):
        from harness.llm import Completion, Usage

        self.models.append(model)
        self.systems.append(system)
        self.prompts.append(prompt)
        new = prompt.split("## New activity (oldest first)\n")[1].split("\n\n## Task")[0]
        first = new.splitlines()[0].removeprefix("- ")
        ops = {"operations": [{"op": "ADD", "id": "", "text": first}]}
        return Completion(text=json.dumps(ops), model=model, usage=Usage())


def test_memory_harness_reads_sessions_in_order_and_recalls_for_the_question() -> None:
    from memory.selfedit import PURPOSES

    llm = _NoteTaker()
    cond = CONDITIONS["memory-lru"](llm, "small-model", 10_000)
    inst = instance()
    notes = cond.history(inst, 10_000)
    assert cond.name == "memory-lru" and cond.heading != CONDITIONS["full"](None, "m", 0).heading
    # One extraction per conversation (sleep after each), oldest first, by the model under test.
    assert len(llm.prompts) == 3 and set(llm.models) == {"small-model"}
    assert set(llm.systems) == {PURPOSES["chat"]}
    assert "ADD a new memory" in llm.prompts[0]
    assert "2023-05-01 09:00 | user: my bike is blue" in llm.prompts[0]
    assert "late talk" in llm.prompts[2]
    # Recall is ranked by the question: the bike note comes first.
    assert notes.splitlines()[0].endswith("my bike is blue")
    # A recall budget too small for any note shows nothing.
    assert CONDITIONS["memory-lru"](_NoteTaker(), "m", 10_000).history(inst, 1) == ""


class _EffortNoteTaker(_NoteTaker):
    def __init__(self) -> None:
        super().__init__()
        self.efforts: list[object] = []

    def complete(self, *, effort: str | None = None, **kwargs: object):
        self.efforts.append(effort)
        return super().complete(**kwargs)


def test_memory_harness_writes_notes_at_the_effort_of_the_run() -> None:
    llm = _EffortNoteTaker()
    CONDITIONS["memory-lru"](llm, "m", 10_000, "minimal").history(instance(), 10_000)
    assert llm.efforts and set(llm.efforts) == {"minimal"}
    # No effort given: note-writing keeps its own cheap default.
    llm = _EffortNoteTaker()
    CONDITIONS["memory-lru"](llm, "m", 10_000).history(instance(), 10_000)
    assert set(llm.efforts) == {"low"}


def test_memory_trace_follows_the_evidence_through_the_memory() -> None:
    inst = instance()
    evidence = sum(t.has_answer for s in inst.sessions for t in s.turns)
    assert evidence  # the fixture marks at least one evidence turn
    # Everything kept and shown: the evidence is recalled.
    _, trace = CONDITIONS["memory-lru"](_NoteTaker(), "m", 10_000).recall(inst, 10_000)
    assert trace.evidence_turns == evidence and trace.evidence_batches >= 1
    assert trace.noted == trace.kept == trace.recalled == trace.evidence_batches
    assert trace.lost_at == "recalled" and trace.quoted_turns == 0
    # Nothing fits the recall budget: kept, not recalled.
    _, trace = CONDITIONS["memory-lru"](_NoteTaker(), "m", 10_000).recall(inst, 1)
    assert trace.lost_at == "kept, not recalled" and trace.shown_notes == 0
    # A store too small to keep any note, and no archive: noted, then dropped.
    _, trace = CONDITIONS["memory-lru"](_NoteTaker(), "m", 0).recall(inst, 10_000)
    assert trace.lost_at == "noted, then dropped" and trace.store_notes == 0
    # The same with an archive: the note is demoted, and recall still reaches it.
    _, trace = CONDITIONS["memory-lru-archive"](_NoteTaker(), "m", 0).recall(inst, 10_000)
    assert trace.archived == trace.evidence_batches and trace.lost_at == "recalled"
    assert trace.quoted_turns >= 1

    class _Silent(_NoteTaker):
        def complete(self, *, model: str, **_: object):
            from harness.llm import Completion, Usage

            return Completion(text='{"operations": []}', model=model, usage=Usage())

    _, trace = CONDITIONS["memory-lru"](_Silent(), "m", 10_000).recall(inst, 10_000)
    assert trace.lost_at == "never noted"


def test_answers_of_a_memory_run_carry_the_trace_and_losses_group_by_stage() -> None:
    from longmemeval.judge import Judged
    from longmemeval.losses import format_losses, losses

    inst = instance()
    cond = CONDITIONS["memory-lru"](_NoteTaker(), "m", 10_000)
    out = answer(FakeLLM("blue"), inst, cond, model="m", history_budget=10_000)
    assert out.trace is not None and out.trace.lost_at == "recalled"
    plain = answer(
        FakeLLM("blue"), inst, CONDITIONS["full"](None, "m", 0), model="m", history_budget=9
    )
    assert plain.trace is None
    judged = [
        Judged(
            question_id=inst.question_id,
            question_type=inst.question_type,
            abstention=False,
            correct=True,
        )
    ]
    rep = losses([out], judged)
    assert rep.by_stage["recalled"].n == 1 and rep.by_stage["recalled"].correct == 1
    assert "recalled" in format_losses(rep)
    with pytest.raises(ValueError):
        losses([plain], judged)


def test_memory_harness_store_budget_evicts() -> None:
    llm = _NoteTaker()
    memory = CONDITIONS["memory-oldest"](llm, "m", 12).remember(instance())
    assert 0 < len(memory.items) < 3


def test_answer_prompt_names_notes_for_memory_conditions() -> None:
    llm = FakeLLM("blue")
    cond = CONDITIONS["memory-lru"](_NoteTaker(), "m", 10_000)
    answer(llm, instance(), cond, model="m", history_budget=10_000)
    assert "## Your notes from past conversations" in llm.prompts[0]


def test_retrieval_quotes_the_most_relevant_passages_within_the_budget() -> None:
    from longmemeval.conditions import Retrieval
    from memory.base import approx_tokens
    from memory.relevance import LexicalRelevance

    inst = instance()
    condition = Retrieval("retrieval-lexical", LexicalRelevance())
    whole = condition.history(inst, 100_000)
    # A turn that shares nothing with the question is never quoted.
    assert "my bike is blue" in whole and all(ln.startswith("> ") for ln in whole.splitlines())
    small = condition.history(inst, 30)
    assert (
        small and approx_tokens(small) <= 30 and set(small.splitlines()) <= set(whole.splitlines())
    )
    assert condition.history(inst, 0) == ""
    assert {"retrieval-lexical", "retrieval-dense", "memory-lru-archive-dense-record"} <= set(
        CONDITIONS
    )


def test_oracle_eviction_keeps_the_evidence_notes_a_policy_would_drop() -> None:
    inst = instance()
    # A store with room for nothing: the policy alone drops every note, evidence included.
    _, trace = CONDITIONS["memory-lru-dense"](_NoteTaker(), "m", 0).recall(inst, 0)
    assert trace.kept == 0
    # The oracle evicts evidence notes last, so with room for some notes they are the ones kept.
    memory = CONDITIONS["memory-lru-dense-oracle"](_NoteTaker(), "m", 12).remember(inst)
    assert memory.items and all(memory.protect(item) for item in memory.items)
    plain = CONDITIONS["memory-lru-dense"](_NoteTaker(), "m", 12).remember(inst)
    assert [i.text for i in plain.items] != [i.text for i in memory.items]


def test_resolve_condition_asks_notes_to_work_out_relative_dates() -> None:
    from memory.selfedit import CHAT_PURPOSE, PURPOSES

    assert "memory-lru-archive-dense-record-resolve" in CONDITIONS
    assert "(about YYYY-MM-DD)" in PURPOSES["chat-resolve"]
    assert "(about YYYY-MM-DD)" not in CHAT_PURPOSE


def test_again_condition_lets_the_model_search_twice_more() -> None:
    from harness.llm import Completion, Usage
    from longmemeval.conditions import CONDITIONS

    class Quiet:
        def complete(self, *, model, **_):
            return Completion(text='{"operations": []}', model=model, usage=Usage())

    name = "memory-lru-archive-dense-record-again"
    condition = CONDITIONS[name](Quiet(), "m", 2000, "minimal")
    assert condition.name == name
    assert condition._make_memory()._search_again == 2
    assert condition._make_memory()._search_relevance is None
    keyword = CONDITIONS[name + "-keyword"](Quiet(), "m", 2000, "minimal")
    assert keyword.name == name + "-keyword"
    assert type(keyword._make_memory()._search_relevance).__name__ == "KeywordRelevance"


def _needs_rendering() -> None:
    pytest.importorskip("PIL")
    from harness.optical import FONT

    if not FONT.is_file():
        pytest.skip(f"no font at {FONT}")


def test_optical_prompt_sends_the_quotes_as_images_and_the_rest_as_text() -> None:
    _needs_rendering()
    from longmemeval.run import build_optical_prompt
    from memory.cache import QUOTES_HEADING

    inst = instance()
    history = "\n".join(
        ["- my bike is blue", QUOTES_HEADING, "> 2023-05-01 09:00 | user: my bike is blue", "> x"]
    )
    how = QuoteImages()
    before, images, captions, after = build_optical_prompt(inst, history, "Your notes", how)
    assert captions == []
    assert before.startswith("## Your notes\n- my bike is blue\n" + QUOTES_HEADING)
    assert "in the images that follow" in before and "> 2023-05-01" not in before
    assert len(images) == 1 and images[0].startswith(b"\x89PNG")
    assert after.startswith("## Today\n") and after.endswith("## Question\n" + inst.question)

    # Nothing quoted: nothing to draw, and the prompt is the ordinary one.
    assert build_optical_prompt(inst, "- my bike is blue", "Your notes", how) == (
        build_prompt(inst, "- my bike is blue", "Your notes"),
        [],
        [],
        "",
    )
    # Quotes without a note above them are still drawn.
    before, images, _, _ = build_optical_prompt(inst, f"\n{QUOTES_HEADING}\n> x", "Your notes", how)
    assert before.startswith("## Your notes\n(none)\n") and len(images) == 1


def test_optical_prompt_keeps_the_best_quotes_as_text_and_draws_the_rest_a_day_an_image() -> None:
    _needs_rendering()
    from longmemeval.run import build_optical_prompt
    from memory.cache import MORE_QUOTES_HEADING, QUOTES_HEADING

    history = "\n".join(
        [
            "- a note",
            QUOTES_HEADING,
            "> 2023-05-02 09:00 | user: my bike is blue",
            MORE_QUOTES_HEADING,
            "> 2023-05-01 09:00 | user: I ride to work",
            "> 2023-05-01 09:01 | assistant: good for you",
            "and for the planet",
            "> 2023-05-03 10:00 | user: it rained",
        ]
    )
    how = QuoteImages(text_share=0.5, by_day=True, careful=True)
    before, images, captions, _ = build_optical_prompt(instance(), history, "Your notes", how)
    assert "> 2023-05-02 09:00 | user: my bike is blue" in before
    assert "I ride to work" not in before and "it rained" not in before
    assert before.split("\n")[-1].startswith(MORE_QUOTES_HEADING + " These are in the images")
    assert "exactly as written" in before
    assert captions == ["2023-05-01:", "2023-05-03:"] and len(images) == 2

    # More days than the endpoint takes images: neighbouring days share an image.
    many = [f"> 2023-06-{d:02d} 09:00 | user: day {d}" for d in range(1, 12)]
    history = "\n".join(["- a note", QUOTES_HEADING, "> x", MORE_QUOTES_HEADING, *many])
    _, images, captions, _ = build_optical_prompt(instance(), history, "Your notes", how)
    assert len(images) == len(captions) == 8
    assert captions[0] == "2023-06-01, 2023-06-02:" and captions[-1] == "2023-06-11:"
    fewer = dataclasses.replace(how, max_images=6)
    _, images, captions, _ = build_optical_prompt(instance(), history, "Your notes", fewer)
    assert len(images) == len(captions) == 6
    deepseek = CONDITIONS["memory-lru-archive-dense-record-optical-head-deepseek"]
    asked = deepseek(_NoteTaker(), "m", 1000).quotes_as_images
    assert (asked.px, asked.max_images, asked.by_day) == (14, 6, True)
    kimi = CONDITIONS["memory-lru-archive-dense-record-optical-head-kimi"]
    asked = kimi(_NoteTaker(), "m", 1000).quotes_as_images
    assert (asked.px, asked.max_images, asked.by_day) == (8, 8, True)


def test_answer_passes_images_only_for_a_condition_that_shows_quotes_as_images() -> None:
    _needs_rendering()
    from harness.llm import Completion, Usage
    from memory.cache import QUOTES_HEADING

    class Recorder:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete(self, **kwargs: object):
            self.calls.append(kwargs)
            return Completion(text="blue", model="m", usage=Usage())

    class Recalls:
        name, heading = "c", "Your notes"

        def __init__(self, quotes_as_images: QuoteImages | None) -> None:
            self.quotes_as_images = quotes_as_images

        def history(self, instance: Instance, budget_tokens: int) -> str:
            return f"- a note\n{QUOTES_HEADING}\n> 2023-05-01 09:00 | user: my bike is blue"

    llm = Recorder()
    answer(llm, instance(), Recalls(None), model="m", history_budget=100)
    answer(llm, instance(), Recalls(QuoteImages()), model="m", history_budget=100)
    answer(llm, instance(), Recalls(QuoteImages(by_day=True)), model="m", history_budget=100)
    text, optical, by_day = llm.calls
    assert "images" not in text and "after_images" not in text
    assert "captions" not in optical and by_day["captions"] == ["2023-05-01:"]
    assert "> 2023-05-01 09:00 | user: my bike is blue" in text["prompt"]
    assert len(optical["images"]) == 1 and "my bike is blue" not in optical["prompt"]
    assert optical["after_images"].endswith("## Question\n" + instance().question)


def test_the_optical_condition_buys_more_quotes_and_asks_for_images() -> None:

    plain = CONDITIONS["memory-lru-archive-dense-record"](_NoteTaker(), "m", 1000)
    optical = CONDITIONS["memory-lru-archive-dense-record-optical"](_NoteTaker(), "m", 1000)
    assert optical.name == "memory-lru-archive-dense-record-optical"
    assert optical.quotes_as_images and not plain.quotes_as_images
    assert optical._make_memory()._quote_cost == OPTICAL_QUOTE_COST < 1
    assert plain._make_memory()._quote_cost == 1

    name = "memory-lru-archive-dense-record-optical"
    larger = CONDITIONS[name + "-14px"](_NoteTaker(), "m", 1000)
    assert larger.name == name + "-14px" and larger.quotes_as_images.px == 14
    assert OPTICAL_QUOTE_COST < larger._make_memory()._quote_cost < 1
    # Charged as text: the same quotes as the plain condition, only sent as images.
    for same, px in ((name + "-same", 12), (name + "-14px-same", 14)):
        condition = CONDITIONS[same](_NoteTaker(), "m", 1000)
        assert condition.name == same and condition.quotes_as_images.px == px
        assert condition._make_memory()._quote_cost == 1
    head = CONDITIONS[name + "-head"](_NoteTaker(), "m", 1000)
    assert head.name == name + "-head" and head.quotes_as_images.by_day
    assert head._make_memory()._full_quote_share == head.quotes_as_images.text_share > 0


def test_a_worked_condition_ends_the_prompt_asking_for_the_working_with_or_without_images() -> None:
    _needs_rendering()
    from harness.llm import Completion, Usage
    from longmemeval.run import SHOW_WORK
    from memory.cache import QUOTES_HEADING

    class Recorder:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete(self, **kwargs: object):
            self.calls.append(kwargs)
            return Completion(text="blue", model="m", usage=Usage())

    class Recalls:
        name, heading, show_work = "c", "Your notes", True

        def __init__(self, quotes_as_images: QuoteImages | None) -> None:
            self.quotes_as_images = quotes_as_images

        def history(self, instance: Instance, budget_tokens: int) -> str:
            return f"- a note\n{QUOTES_HEADING}\n> 2023-05-01 09:00 | user: my bike is blue"

    llm = Recorder()
    answer(llm, instance(), Recalls(None), model="m", history_budget=100)
    answer(llm, instance(), Recalls(QuoteImages()), model="m", history_budget=100)
    text, optical = llm.calls
    end = "## Question\n" + instance().question + "\n\n## How to answer\n" + SHOW_WORK
    assert text["prompt"].endswith(end) and optical["after_images"].endswith(end)
    assert SHOW_WORK not in build_prompt(instance(), "- a note")

    name = "memory-lru-archive-dense-record"
    for worked in (name + "-worked", name + "-optical-head-worked", name + "-optical-same-worked"):
        condition = CONDITIONS[worked](_NoteTaker(), "m", 1000)
        assert condition.name == worked and condition.show_work
    assert not CONDITIONS[name](_NoteTaker(), "m", 1000).show_work


def test_each_part_of_the_optical_head_condition_can_be_taken_away():
    name = "memory-lru-archive-dense-record-optical-head"
    whole = CONDITIONS[name](_NoteTaker(), "m", 1000).quotes_as_images
    assert (whole.text_share, whole.by_day, whole.careful) == (0.4, True, True)
    for part, changed in (
        ("no-text", {"text_share": 0.0}),
        ("no-days", {"by_day": False, "cost": OPTICAL_QUOTE_COST}),
        ("no-line", {"careful": False}),
    ):
        condition = CONDITIONS[f"{name}-{part}"](_NoteTaker(), "m", 1000)
        assert condition.name == f"{name}-{part}"
        assert condition.quotes_as_images == dataclasses.replace(whole, **changed)
