"""Answer LongMemEval questions under one condition and save the answers.

    uv run python -m longmemeval.run --condition full --variant s --history-budget 100000
    uv run python -m longmemeval.run --condition evidence --variant oracle --n 50

Runs use the 150-question ``dev`` split unless told otherwise; the other 350 are held out.

Answers go to ``runs/<name>/answers.jsonl`` (gitignored: they quote the dataset). Each line
has the ``question_id`` and ``hypothesis`` fields the benchmark's own scorer reads, so the
file can also be scored with it. Score a run here with ``longmemeval.judge``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
from collections.abc import Callable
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
    QuoteImages,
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
from memory.cache import MORE_QUOTES_HEADING, QUOTES_HEADING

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


SHOW_WORK = (
    "First list the dated facts from the record that you are using, then work out the answer "
    "from them. If the record does not say what is asked, say that you do not have that "
    "information."
)


def _asked(instance: Instance, show_work: bool = False) -> str:
    return "\n\n".join(
        [
            f"## Today\n{instance.question_date:%Y-%m-%d (%a) %H:%M}",
            "## Question\n" + instance.question,
            *(["## How to answer\n" + SHOW_WORK] * show_work),
        ]
    )


def build_prompt(
    instance: Instance, history: str, heading: str = SESSIONS_HEADING, show_work: bool = False
) -> str:
    return f"## {heading}\n" + (history or "(none)") + "\n\n" + _asked(instance, show_work)


IMAGES_NOTE = " The passages are in the images that follow, in the order they were said."
MORE_IMAGES_NOTE = " These are in the images that follow, in the order they were said."
BY_DAY_NOTE = " Each image holds one day, named above it."
CAREFUL_NOTE = (
    " Read numbers, names and dates in the images exactly as written. Where two passages "
    "disagree, the later one is current."
)
MAX_IMAGES = 8  # the most the endpoint's models take in one request
_DAY = re.compile(r"> (\d{4}-\d{2}-\d{2}) ")


def _by_day(quotes: list[str]) -> list[tuple[str, list[str]]]:
    """Quote lines grouped by the day each opens with; a line without one stays with the
    lines before it."""
    days: list[tuple[str, list[str]]] = []
    for line in quotes:
        said = _DAY.match(line)
        if said and (not days or days[-1][0] != said[1]):
            days.append((said[1], []))
        if not days:
            days.append(("", []))
        days[-1][1].append(line)
    return days


def build_optical_prompt(
    instance: Instance, history: str, heading: str, how: QuoteImages, show_work: bool = False
) -> tuple[str, list[bytes], list[str], str]:
    """The answer prompt with recalled quotes as images: the text before the images, the
    images, a caption for each (none unless ``how.by_day``), and the text after them. The
    quotes drawn are those under the recall's second heading when it has one, and all of
    them otherwise. A recall without quotes has no images, and its prompt is
    :func:`build_prompt`'s."""
    from harness import optical

    cut, note = MORE_QUOTES_HEADING, MORE_IMAGES_NOTE
    text, found, quotes = history.partition(f"\n{cut}\n")
    if not found:
        cut, note = QUOTES_HEADING, IMAGES_NOTE
        text, found, quotes = history.partition(f"\n{cut}\n")
    if not found:
        return build_prompt(instance, history, heading, show_work), [], [], ""
    note += BY_DAY_NOTE * how.by_day + CAREFUL_NOTE * how.careful
    before = f"## {heading}\n{text or '(none)'}\n{cut}{note}"
    days = _by_day(quotes.split("\n")) if how.by_day else [("", quotes.split("\n"))]
    while True:
        images: list[bytes] = []
        captions: list[str] = []
        for day, lines in days:
            drawn = optical.render_png(lines, px=how.px)
            images += drawn
            captions += [f"{day}:"] * len(drawn)
        if len(images) <= MAX_IMAGES or len(days) == 1:
            break
        # Too many images: the two neighbouring days with the fewest lines share one.
        k = min(range(len(days) - 1), key=lambda k: len(days[k][1]) + len(days[k + 1][1]))
        merged = (f"{days[k][0]}, {days[k + 1][0]}", days[k][1] + days[k + 1][1])
        days[k : k + 2] = [merged]
    return before, images, captions if how.by_day else [], _asked(instance, show_work)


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
    show_work = getattr(condition, "show_work", False)
    prompt = build_prompt(instance, history, condition.heading, show_work)
    shown: dict[str, object] = {}
    how = getattr(condition, "quotes_as_images", None)
    if how is not None:
        optical = build_optical_prompt(instance, history, condition.heading, how, show_work)
        if optical[1]:
            prompt, images, captions, after = optical
            shown = {"images": images, "after_images": after}
            if captions:
                shown["captions"] = captions
    completion = llm.complete(
        model=model,
        system=SYSTEM,
        prompt=prompt,
        max_tokens=max_tokens,
        effort=effort,
        tag="lme_answer",
        **shown,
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


class IncompleteRunError(RuntimeError):
    """Some questions raised instead of being answered. The others were answered (and, when
    the run has a file, kept in its partial file), so a rerun pays only for these and for
    answers that did not finish normally: the rest come back from the response cache."""

    def __init__(self, failures: dict[str, Exception], answered: int) -> None:
        self.failures = failures
        self.answered = answered
        qid, first = next(iter(failures.items()))
        super().__init__(
            f"{len(failures)} of {answered + len(failures)} questions failed; "
            f"first {qid}: {first!r}"
        )


def partial_path(out: Path) -> Path:
    """Where a run's answers collect, as each is ready, until every question is answered:
    ``answers.jsonl`` -> ``answers.partial.jsonl``."""
    return out.with_name(out.name.removesuffix(".jsonl") + ".partial.jsonl")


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
    out: Path | None = None,
) -> list[Answer]:
    """Answer every instance, ``workers`` at a time; the answers come back in question order.

    With ``out``, each answer is appended to :func:`partial_path` the moment it is ready, so
    a run that stops keeps what it finished. ``out`` itself is written only once every
    question is answered: it never holds an incomplete run for a judge to grade, and a rerun
    that fails leaves an earlier complete run in place. A question that raises does not stop
    the others: once all are done, the partial file is rewritten in question order and
    :class:`IncompleteRunError` names the questions that failed."""
    partial = partial_path(out) if out is not None else None
    if partial is not None:
        partial.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with partial.open("w", encoding="utf-8") if partial else contextlib.nullcontext() as log:

        def one(instance: Instance) -> Answer:
            result = answer(
                llm,
                instance,
                condition,
                model=model,
                history_budget=history_budget,
                effort=effort,
                max_tokens=max_tokens,
            )
            if log:
                with lock:
                    log.write(result.model_dump_json() + "\n")
                    log.flush()
            return result

        answers, failures = _answer_all(one, instances, workers)
    if failures:
        if partial is not None:
            write_answers(answers, partial)
        raise IncompleteRunError(failures, len(answers)) from next(iter(failures.values()))
    if out is not None and partial is not None:
        write_answers(answers, out)
        partial.unlink()
    return answers


def _answer_all(
    one: Callable[[Instance], Answer], instances: list[Instance], workers: int
) -> tuple[list[Answer], dict[str, Exception]]:
    """Every instance through ``one``: the answers in question order, and the errors of the
    questions that raised. An interrupt drops the questions not yet started."""
    answers: list[Answer] = []
    failures: dict[str, Exception] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, instance) for instance in instances]
        try:
            for instance, future in zip(instances, futures, strict=True):
                try:
                    answers.append(future.result())
                except Exception as error:
                    failures[instance.question_id] = error
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return answers, failures


def write_answers(answers: list[Answer], path: Path) -> None:
    """Replace ``path`` whole, so a crash mid-write never leaves it half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for a in answers:
            f.write(a.model_dump_json() + "\n")
    os.replace(tmp, path)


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
            "their notes at the same effort unless --note-effort says otherwise."
        ),
    ] = None,
    note_effort: Annotated[
        str | None,
        typer.Option(
            help="memory-* conditions: reasoning effort the notes are written at, when it is "
            "not the answering model's. Lets a run answer at one effort from notes written "
            "(and cached) at another."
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
    out = Path("runs") / (name or f"lme-{condition}") / "answers.jsonl"
    llm = default_llm()
    try:
        answers = run(
            llm,
            instances,
            CONDITIONS[condition](llm, model, store_budget, note_effort or effort),
            model=model,
            history_budget=history_budget,
            workers=workers,
            effort=effort,
            max_tokens=max_tokens,
            out=out,
        )
    except IncompleteRunError as error:
        typer.echo(
            f"{error}\nThe {error.answered} finished answers are in {partial_path(out)}; "
            f"{out.name} is written only once every question is answered. Failed: "
            f"{', '.join(error.failures)}. Rerun the same command to answer the rest.",
            err=True,
        )
        raise
    (out.parent / "config.json").write_text(
        json.dumps(
            {
                "benchmark": "longmemeval",
                "condition": condition,
                "variant": variant,
                "model": model,
                "effort": effort,
                "note_effort": note_effort or effort if condition.startswith("memory-") else None,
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
