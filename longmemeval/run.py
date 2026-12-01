"""Answer LongMemEval questions under one condition and save the answers.

    uv run python -m longmemeval.run --condition full --variant s --history-budget 100000
    uv run python -m longmemeval.run --condition evidence --variant oracle --n 50

Runs use the 150-question ``dev`` split unless told otherwise; the other 350 are held out.

Answers go to ``runs/<name>/answers.jsonl`` (gitignored: they quote the dataset). Each line
has the ``question_id`` and ``hypothesis`` fields the benchmark's own scorer reads, so the
file can also be scored with it. Score a run here with ``longmemeval.judge``.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

from harness.llm import (
    DECISION_MODEL,
    LLM,
    OPENAI_COMPAT_TIER,
    Usage,
    default_llm,
    env_value,
    is_claude,
)
from longmemeval.conditions import (
    CONDITIONS,
    SESSIONS_HEADING,
    Condition,
    MemoryHarness,
    MemoryTrace,
)
from longmemeval.loader import (
    DATA_DIR,
    FILES,
    SPLITS,
    Instance,
    fingerprint,
    load,
    path_of,
    split,
    subsample,
)
from memory.base import approx_tokens

SYSTEM = (
    "You are an assistant with a record of your past conversations with one user. Answer "
    "the user's question from that record. Give the answer directly and briefly, with the "
    "reasoning only where the question needs dates or counts worked out. If the record does "
    "not contain what is asked, say that you do not have that information; do not guess."
)


class Answer(BaseModel):
    question_id: str
    question_type: str
    abstention: bool
    hypothesis: str
    condition: str
    history_tokens: int  # by approx_tokens, the ruler budgets are set in
    usage: Usage
    stop_reason: str | None = None
    from_cache: bool = False
    trace: MemoryTrace | None = None  # memory-* conditions: how far the evidence got


def build_prompt(instance: Instance, history: str, heading: str = SESSIONS_HEADING) -> str:
    return "\n\n".join(
        [
            f"## {heading}\n" + (history or "(none)"),
            f"## Today\n{instance.question_date:%Y-%m-%d (%a) %H:%M}",
            "## Question\n" + instance.question,
        ]
    )


def answer(
    llm: LLM,
    instance: Instance,
    condition: Condition,
    *,
    model: str,
    history_budget: int,
    max_tokens: int = 1024,
    effort: str | None = None,
) -> Answer:
    trace = None
    if isinstance(condition, MemoryHarness):
        history, trace = condition.recall(instance, history_budget)
    else:
        history = condition.history(instance, history_budget)
    completion = llm.complete(
        model=model,
        system=SYSTEM,
        prompt=build_prompt(instance, history, condition.heading),
        max_tokens=max_tokens,
        effort=effort,
        tag="lme_answer",
    )
    return Answer(
        question_id=instance.question_id,
        question_type=instance.question_type,
        abstention=instance.abstention,
        hypothesis=completion.text.strip(),
        condition=condition.name,
        history_tokens=approx_tokens(history),
        usage=completion.usage,
        stop_reason=completion.stop_reason,
        from_cache=completion.from_cache,
        trace=trace,
    )


def run(
    llm: LLM,
    instances: list[Instance],
    condition: Condition,
    *,
    model: str,
    history_budget: int,
    workers: int = 8,
    effort: str | None = None,
    max_tokens: int = 1024,
) -> list[Answer]:
    def one(instance: Instance) -> Answer:
        return answer(
            llm,
            instance,
            condition,
            model=model,
            history_budget=history_budget,
            effort=effort,
            max_tokens=max_tokens,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, instances))


def write_answers(answers: list[Answer], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")


def read_answers(path: Path) -> list[Answer]:
    with path.open(encoding="utf-8") as f:
        return [Answer.model_validate_json(line) for line in f if line.strip()]


def main(
    condition: Annotated[str, typer.Option(help=f"One of: {', '.join(CONDITIONS)}")] = "full",
    variant: Annotated[str, typer.Option(help=f"History size: {', '.join(FILES)}")] = "s",
    name: Annotated[str | None, typer.Option(help="Run name (default: lme-<condition>).")] = None,
    split_name: Annotated[
        str, typer.Option("--split", help=f"Questions: {', '.join(SPLITS)}. Tune on dev only.")
    ] = "dev",
    final: Annotated[
        bool, typer.Option(help="Required to touch held-out questions (splits test and all).")
    ] = False,
    n: Annotated[int, typer.Option(help="Fewer questions from the split; 0 means all of it.")] = 0,
    model: Annotated[str, typer.Option(help="Model that answers.")] = DECISION_MODEL,
    effort: Annotated[
        str | None,
        typer.Option(
            help="Reasoning effort of the answering model (e.g. minimal, low, medium); "
            "the server's default when left out. memory-* conditions write and rewrite "
            "their notes at the same effort."
        ),
    ] = None,
    max_tokens: Annotated[
        int,
        typer.Option(
            help="Room for the visible answer. Reasoning gets its own room on top, by --effort."
        ),
    ] = 1024,
    history_budget: Annotated[
        int,
        typer.Option(
            help="Tokens shown per question (harness ruler): sessions, or recalled notes."
        ),
    ] = 100_000,
    store_budget: Annotated[
        int, typer.Option(help="memory-* conditions: tokens the note store is cut to at sleep.")
    ] = 4000,
    data_dir: Annotated[Path, typer.Option()] = DATA_DIR,
    workers: Annotated[int, typer.Option(help="Questions answered in parallel.")] = 8,
) -> None:
    if condition not in CONDITIONS:
        raise typer.BadParameter(f"unknown condition {condition!r}")
    path = path_of(variant, data_dir)
    if not path.exists():
        raise typer.BadParameter(
            f"{path} not found: run `uv run python -m longmemeval.loader --variant {variant}`"
        )
    if split_name not in SPLITS:
        raise typer.BadParameter(f"unknown split {split_name!r}")
    if split_name != "dev" and not final:
        raise typer.BadParameter(
            f"split {split_name!r} includes held-out questions: pass --final, and only for a "
            "run whose method is already fixed"
        )
    instances = subsample(split(load(path), split_name), n)
    llm = default_llm()
    answers = run(
        llm,
        instances,
        CONDITIONS[condition](llm, model, store_budget, effort),
        model=model,
        history_budget=history_budget,
        workers=workers,
        effort=effort,
        max_tokens=max_tokens,
    )
    out = Path("runs") / (name or f"lme-{condition}") / "answers.jsonl"
    write_answers(answers, out)
    (out.parent / "config.json").write_text(
        json.dumps(
            {
                "benchmark": "longmemeval",
                "condition": condition,
                "variant": variant,
                "model": model,
                "effort": effort,
                "max_tokens": max_tokens,
                "service_tier": None if is_claude(model) else env_value(OPENAI_COMPAT_TIER),
                "split": split_name,
                "n": len(instances),
                "questions_fingerprint": fingerprint(instances),
                "history_budget": history_budget,
                "store_budget": store_budget if condition.startswith("memory-") else None,
            },
            indent=2,
        )
    )
    tokens = sorted(a.history_tokens for a in answers)
    cut_off = sum(a.stop_reason not in (None, "end_turn") for a in answers)
    typer.echo(
        f"{len(answers)} answers, history tokens median {tokens[len(tokens) // 2]} "
        f"max {tokens[-1]}; {cut_off} cut off or refused"
    )
    typer.echo(f"answers -> {out}  (question set {fingerprint(instances)})")
    typer.echo(f"score with: uv run python -m longmemeval.judge {out.parent} --variant {variant}")


if __name__ == "__main__":
    typer.run(main)
