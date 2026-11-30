"""Grade a LongMemEval run with an LLM judge and report accuracy by question type.

    uv run python -m longmemeval.judge runs/lme-full --variant s

Follows the benchmark's protocol: one yes/no call per answer, with a grading rule that
depends on the question type, and accuracy as the share of yes. The judge may reason
briefly before its verdict, which the benchmark's 10-token judge cannot. The prompts are written for
this repository (same rules, different wording) and the default judge is not the paper's
GPT-4o, so numbers are comparable between our own runs, not with published ones. To get
published-protocol numbers, score ``answers.jsonl`` with the benchmark's own script.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from harness.llm import LLM, SLEEP_MODEL, default_llm
from longmemeval.loader import DATA_DIR, FILES, QUESTION_TYPES, Instance, load, path_of
from longmemeval.run import Answer, read_answers

JUDGE_MODEL = SLEEP_MODEL

SYSTEM = (
    "You grade answers to questions. You may reason in a sentence or two; then finish with a "
    "last line that is exactly yes or exactly no."
)

_CONTAINS = (
    "Say yes if the response contains the correct answer, is equivalent to it, or contains "
    "every intermediate step needed to reach it. Say no if it gives only part of what the "
    "correct answer requires, or something else."
)
_RULES = {
    "single-session-user": _CONTAINS,
    "single-session-assistant": _CONTAINS,
    "multi-session": _CONTAINS,
    "temporal-reasoning": _CONTAINS
    + " Do not penalise an off-by-one count of days, weeks or months (19 days for a correct "
    "answer of 18 is still yes).",
    "knowledge-update": "Say yes if the response gives the correct, most recent answer. "
    "Mentioning earlier, outdated information as well is fine as long as the answer it "
    "settles on is the correct one. Otherwise say no.",
    "single-session-preference": "The reference describes what a response personalised to "
    "this user should look like. Say yes if the response recalls and uses the user's "
    "personal information correctly; it does not have to cover every point of the "
    "reference. Otherwise say no.",
}
_ABSTENTION = (
    "This question cannot be answered from what the model was given; the reference explains "
    "why. Say yes if the response recognises that, for example by saying the information is "
    "missing or that only something related is known. Say no if it gives an answer anyway."
)


class Judged(BaseModel):
    question_id: str
    question_type: str
    abstention: bool
    correct: bool | None  # None when the judge's reply was not a yes or a no


def rule_for(instance: Instance) -> str:
    if instance.abstention:
        return _ABSTENTION
    if instance.question_type not in _RULES:
        raise ValueError(f"no grading rule for question type {instance.question_type!r}")
    return _RULES[instance.question_type]


def judge_prompt(instance: Instance, hypothesis: str) -> str:
    return "\n\n".join(
        [
            rule_for(instance),
            "Question: " + instance.question,
            "Reference: " + instance.answer,
            "Model response: " + (hypothesis or "(empty)"),
            "Is the model response correct? Finish with a last line of yes or no.",
        ]
    )


def parse_verdict(text: str) -> bool | None:
    """The verdict is the reply's last line, which must be yes or no (marks and a full stop
    allowed). Anything else is unusable. The benchmark's script accepts any reply containing
    "yes"; a judge that reasons aloud would pass "no, though yes in part"."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    last = lines[-1].strip().strip("*\"'`. ").lower() if lines else ""
    return {"yes": True, "no": False}.get(last)


def judge(llm: LLM, instance: Instance, answer: Answer, *, model: str) -> Judged:
    completion = llm.complete(
        model=model,
        system=SYSTEM,
        prompt=judge_prompt(instance, answer.hypothesis),
        max_tokens=512,
        tag="lme_judge",
    )
    return Judged(
        question_id=instance.question_id,
        question_type=instance.question_type,
        abstention=instance.abstention,
        correct=parse_verdict(completion.text),
    )


class Score(BaseModel):
    n: int
    accuracy: float
    low: float  # 95% bootstrap interval
    high: float


class Report(BaseModel):
    overall: Score
    by_type: dict[str, Score]
    abstention: Score | None
    answerable: Score | None
    unusable_verdicts: int


def _score(marks: Sequence[bool], resamples: int = 2000, seed: int = 0) -> Score:
    rng = random.Random(seed)
    n = len(marks)
    means = sorted(sum(rng.choices(marks, k=n)) / n for _ in range(resamples))
    return Score(
        n=n,
        accuracy=sum(marks) / n,
        low=means[int(0.025 * resamples)],
        high=means[int(0.975 * resamples) - 1],
    )


def summarize(judged: Sequence[Judged]) -> Report:
    """Accuracy overall, per question type, and on abstention and answerable questions.

    As in the benchmark, abstention questions also count inside their question type. A
    verdict the judge did not give counts as wrong, and is reported.
    """
    if not judged:
        raise ValueError("nothing to score")
    by_type: dict[str, list[bool]] = defaultdict(list)
    for j in judged:
        by_type[j.question_type].append(bool(j.correct))
    held = [bool(j.correct) for j in judged if j.abstention]
    rest = [bool(j.correct) for j in judged if not j.abstention]
    order = [*QUESTION_TYPES, *sorted(set(by_type) - set(QUESTION_TYPES))]
    return Report(
        overall=_score([bool(j.correct) for j in judged]),
        by_type={t: _score(by_type[t]) for t in order if t in by_type},
        abstention=_score(held) if held else None,
        answerable=_score(rest) if rest else None,
        unusable_verdicts=sum(j.correct is None for j in judged),
    )


def format_report(rep: Report) -> str:
    def row(label: str, s: Score) -> str:
        return f"  {label:<28} {s.accuracy:.3f}  [{s.low:.3f}, {s.high:.3f}]  n={s.n}"

    lines = [row("overall", rep.overall)]
    lines += [row(qtype, s) for qtype, s in rep.by_type.items()]
    if rep.answerable:
        lines.append(row("answerable questions", rep.answerable))
    if rep.abstention:
        lines.append(row("abstention questions", rep.abstention))
    if rep.unusable_verdicts:
        lines.append(f"  judge replies that were not yes or no: {rep.unusable_verdicts}")
    return "\n".join(lines)


def read_judged(path: Path) -> list[Judged]:
    with path.open(encoding="utf-8") as f:
        return [Judged.model_validate_json(line) for line in f if line.strip()]


def main(
    run_dir: Annotated[Path, typer.Argument(help="Run directory with answers.jsonl.")],
    variant: Annotated[str, typer.Option(help=f"File the run used: {', '.join(FILES)}")] = "s",
    model: Annotated[str, typer.Option(help="Judge model.")] = JUDGE_MODEL,
    data_dir: Annotated[Path, typer.Option()] = DATA_DIR,
    workers: Annotated[int, typer.Option()] = 8,
) -> None:
    instances = {i.question_id: i for i in load(path_of(variant, data_dir))}
    answers = read_answers(run_dir / "answers.jsonl")
    missing = [a.question_id for a in answers if a.question_id not in instances]
    if missing:
        raise typer.BadParameter(f"{len(missing)} answers are not questions of variant {variant}")
    llm = default_llm()

    def one(a: Answer) -> Judged:
        return judge(llm, instances[a.question_id], a, model=model)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        judged = list(pool.map(one, answers))
    with (run_dir / "judged.jsonl").open("w", encoding="utf-8") as f:
        for j in judged:
            f.write(j.model_dump_json() + "\n")
    report = summarize(judged)
    (run_dir / "scores.json").write_text(
        json.dumps({"judge_model": model, **report.model_dump()}, indent=2)
    )
    typer.echo(f"{run_dir.name}: judged by {model}")
    typer.echo(format_report(report))


if __name__ == "__main__":
    typer.run(main)
