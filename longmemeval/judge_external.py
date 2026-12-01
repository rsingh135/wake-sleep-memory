"""Grade a run with a judge outside this harness, keeping our prompts, verdict rule and scoring.

For a judge that is not reachable through ``harness.llm`` (for example Claude Code subagents),
export the run's judge prompts in batches, have the judge answer each prompt on its own, then
score the replies exactly as ``longmemeval.judge`` would:

    uv run python -m longmemeval.judge_external export runs/lme-full-glm --variant s
    # for each runs/lme-full-glm/judge/batch-NNN.jsonl, the judge writes
    # batch-NNN.verdicts.jsonl: one {"question_id": ..., "reply": ...} per line, where the
    # reply answers that line's prompt under judge/SYSTEM.txt and ends in yes or no
    uv run python -m longmemeval.judge_external score runs/lme-full-glm --variant s \\
        --judge "claude-opus-5-5, medium effort, Claude Code subagents"
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from longmemeval.judge import (
    SYSTEM,
    Judged,
    Report,
    format_report,
    judge_prompt,
    parse_verdict,
    summarize,
)
from longmemeval.loader import DATA_DIR, FILES, Instance, load, path_of
from longmemeval.run import Answer, read_answers

JUDGE_DIR = "judge"
BATCH_GLOB = "batch-*[0-9].jsonl"
VERDICT_GLOB = "batch-*.verdicts.jsonl"
DEFAULT_BATCH_SIZE = 50


class VerdictMismatchError(ValueError):
    """The judge's replies do not cover the run's current answers exactly once each."""


def _gradable_answers(run_dir: Path, instances: dict[str, Instance]) -> list[Answer]:
    answers = read_answers(run_dir / "answers.jsonl")
    unknown = [a.question_id for a in answers if a.question_id not in instances]
    if unknown:
        raise VerdictMismatchError(
            f"{len(unknown)} answers are not questions of this variant: {unknown[:5]}"
        )
    ids = [a.question_id for a in answers]
    if len(set(ids)) != len(ids):
        raise VerdictMismatchError("a question is answered more than once in answers.jsonl")
    return answers


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def export_batches(
    run_dir: Path, instances: dict[str, Instance], batch_size: int = DEFAULT_BATCH_SIZE
) -> list[Path]:
    """Write the judge prompt for every answer in ``run_dir``, ``batch_size`` per file.

    Batches and verdicts of an earlier export are removed: they belong to other prompts."""
    answers = _gradable_answers(run_dir, instances)
    out = run_dir / JUDGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for stale in [*out.glob(BATCH_GLOB), *out.glob(VERDICT_GLOB)]:
        stale.unlink()
    (out / "SYSTEM.txt").write_text(SYSTEM, encoding="utf-8")
    paths = []
    for k, start in enumerate(range(0, len(answers), batch_size)):
        path = out / f"batch-{k:03d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for a in answers[start : start + batch_size]:
                prompt = judge_prompt(instances[a.question_id], a.hypothesis)
                f.write(json.dumps({"question_id": a.question_id, "prompt": prompt}) + "\n")
        paths.append(path)
    return paths


def read_replies(
    run_dir: Path, instances: dict[str, Instance], answers: list[Answer]
) -> dict[str, str]:
    """Every judge reply under ``run_dir/judge``, by question id.

    Each verdict file must answer its batch's questions in order, and that batch's prompts
    must still be the ones the run's current answers produce."""
    current = {a.question_id: a.hypothesis for a in answers}
    replies: dict[str, str] = {}
    for path in sorted((run_dir / JUDGE_DIR).glob(VERDICT_GLOB)):
        batch = path.with_name(path.name.replace(".verdicts", ""))
        if not batch.exists():
            raise VerdictMismatchError(f"{path.name} has no {batch.name}")
        prompts = _read_jsonl(batch)
        rows = _read_jsonl(path)
        if [r.get("question_id") for r in rows] != [b["question_id"] for b in prompts]:
            raise VerdictMismatchError(f"{path.name} does not answer the questions of {batch.name}")
        for b in prompts:
            qid = b["question_id"]
            if qid in current and b["prompt"] != judge_prompt(instances[qid], current[qid]):
                raise VerdictMismatchError(
                    f"{batch.name} was exported from other answers: re-export and re-judge"
                )
        for row in rows:
            if row["question_id"] in replies:
                raise VerdictMismatchError(f"{row['question_id']} judged twice ({path.name})")
            replies[row["question_id"]] = row.get("reply") or ""
    return replies


def score_run(run_dir: Path, instances: dict[str, Instance], judge_label: str) -> Report:
    """Score the judge's replies and write ``judged.jsonl`` and ``scores.json``, as
    ``longmemeval.judge`` does."""
    answers = _gradable_answers(run_dir, instances)
    replies = read_replies(run_dir, instances, answers)
    missing = [a.question_id for a in answers if a.question_id not in replies]
    if missing:
        raise VerdictMismatchError(f"no verdict for {len(missing)} answers: {missing[:5]}")
    extra = sorted(set(replies) - {a.question_id for a in answers})
    if extra:
        raise VerdictMismatchError(f"{len(extra)} verdicts are not in the run: {extra[:5]}")
    judged = [
        Judged(
            question_id=a.question_id,
            question_type=instances[a.question_id].question_type,
            abstention=instances[a.question_id].abstention,
            correct=parse_verdict(replies[a.question_id]),
        )
        for a in answers
    ]
    with (run_dir / "judged.jsonl").open("w", encoding="utf-8") as f:
        for j in judged:
            f.write(j.model_dump_json() + "\n")
    report = summarize(judged)
    (run_dir / "scores.json").write_text(
        json.dumps({"judge_model": judge_label, **report.model_dump()}, indent=2)
    )
    return report


app = typer.Typer(no_args_is_help=True, add_completion=False)
RunDir = Annotated[Path, typer.Argument(help="Run directory with answers.jsonl.")]
Variant = Annotated[str, typer.Option(help=f"File the run used: {', '.join(FILES)}")]


def _instances(variant: str, data_dir: Path) -> dict[str, Instance]:
    return {i.question_id: i for i in load(path_of(variant, data_dir))}


@app.command()
def export(
    run_dir: RunDir,
    variant: Variant = "s",
    batch_size: Annotated[int, typer.Option(help="Prompts per batch file.")] = DEFAULT_BATCH_SIZE,
    data_dir: Annotated[Path, typer.Option()] = DATA_DIR,
) -> None:
    """Write the run's judge prompts to RUN_DIR/judge/batch-NNN.jsonl."""
    paths = export_batches(run_dir, _instances(variant, data_dir), batch_size)
    typer.echo(f"{len(paths)} batches -> {run_dir / JUDGE_DIR}")


@app.command()
def score(
    run_dir: RunDir,
    judge: Annotated[str, typer.Option(help="Judge as recorded in scores.json.")],
    variant: Variant = "s",
    data_dir: Annotated[Path, typer.Option()] = DATA_DIR,
) -> None:
    """Score RUN_DIR/judge/batch-NNN.verdicts.jsonl into judged.jsonl and scores.json."""
    report = score_run(run_dir, _instances(variant, data_dir), judge)
    typer.echo(f"{run_dir.name}: judged by {judge}")
    typer.echo(format_report(report))


if __name__ == "__main__":
    app()
