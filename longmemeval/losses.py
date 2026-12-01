"""Where a memory run lost the evidence: accuracy by the stage the evidence got to.

    uv run python -m longmemeval.losses runs/lme-memory-lru-qwen

Needs a judged run of a ``memory-*`` condition. Each answerable question is filed under the
first stage that not all of its evidence passed (see ``MemoryTrace``):

* never noted: no note was written from a batch that held evidence;
* noted, then dropped: a note was written, and deleted or evicted since;
* kept, not recalled: a note is in the store or the archive, and was not shown;
* recalled: a note from every evidence batch was shown.

A wrong answer under "recalled" means the note did not hold the evidence, or the model
misread it; the trace cannot tell these apart. Abstention questions have no evidence to
follow and are listed on their own.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from longmemeval.conditions import NO_EVIDENCE, STAGES
from longmemeval.judge import Judged, read_judged
from longmemeval.run import Answer, read_answers


class Stage(BaseModel):
    n: int
    correct: int


class Losses(BaseModel):
    by_stage: dict[str, Stage]
    by_type: dict[str, dict[str, Stage]]
    quoted: Stage  # answerable questions with every evidence turn quoted from the raw record
    failed_writes: int


def losses(answers: Sequence[Answer], judged: Sequence[Judged]) -> Losses:
    correct = {j.question_id: bool(j.correct) for j in judged}
    if sorted(correct) != sorted(a.question_id for a in answers):
        raise ValueError("judged.jsonl does not cover the run's answers exactly once each")
    untraced = [a.question_id for a in answers if a.trace is None]
    if untraced:
        raise ValueError(f"{len(untraced)} answers carry no memory trace: not a memory-* run?")
    marks: dict[str, list[bool]] = defaultdict(list)
    typed: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    quoted: list[bool] = []
    for a in answers:
        assert a.trace is not None
        stage = NO_EVIDENCE if a.abstention else a.trace.lost_at
        marks[stage].append(correct[a.question_id])
        typed[a.question_type][stage].append(correct[a.question_id])
        if stage != NO_EVIDENCE and a.trace.quoted_turns == a.trace.evidence_turns:
            quoted.append(correct[a.question_id])

    def count(m: Sequence[bool]) -> Stage:
        return Stage(n=len(m), correct=sum(m))

    return Losses(
        by_stage={s: count(marks[s]) for s in STAGES if marks[s]},
        by_type={t: {s: count(m[s]) for s in STAGES if m[s]} for t, m in sorted(typed.items())},
        quoted=count(quoted),
        failed_writes=sum(a.trace.failed_writes for a in answers if a.trace),
    )


def format_losses(rep: Losses) -> str:
    def row(label: str, s: Stage) -> str:
        share = f"{s.correct / s.n:.3f}" if s.n else "  -  "
        return f"  {label:<28} n={s.n:<4} correct={s.correct:<4} accuracy={share}"

    lines = ["evidence got as far as:"]
    lines += [row(stage, s) for stage, s in rep.by_stage.items()]
    lines.append(row("every evidence turn quoted", rep.quoted))
    for qtype, stages in rep.by_type.items():
        lines.append(qtype)
        lines += [row(stage, s) for stage, s in stages.items()]
    if rep.failed_writes:
        lines.append(f"  note-writing replies that were unusable: {rep.failed_writes}")
    return "\n".join(lines)


def main(
    run_dir: Annotated[Path, typer.Argument(help="Judged run of a memory-* condition.")],
) -> None:
    rep = losses(read_answers(run_dir / "answers.jsonl"), read_judged(run_dir / "judged.jsonl"))
    (run_dir / "losses.json").write_text(json.dumps(rep.model_dump(), indent=2))
    typer.echo(format_losses(rep))


if __name__ == "__main__":
    typer.run(main)
