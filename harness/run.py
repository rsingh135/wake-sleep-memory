"""Run one condition over the scored decision samples and print its report.

Usage:
    uv run python -m harness.run --condition none --n 200 --name a0-pilot
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer

from evaluation.report import format_report, read_history, read_strata, summarize
from harness.agent import VARIANTS
from harness.llm import DECISION_MODEL, OPENAI_COMPAT_TIER, default_llm, env_value, is_claude
from harness.runner import DECISION_EFFORT, RunConfig, run_condition, write_records
from memory.base import MemoryModule
from memory.registry import CONDITIONS
from pab.label_intents import read_labels
from pab.loader import load_all
from pab.samples import fingerprint, read_jsonl, subsample_eval


def main(
    condition: Annotated[str, typer.Option(help=f"One of: {', '.join(CONDITIONS)}")] = "none",
    name: Annotated[str | None, typer.Option(help="Run name (default: condition).")] = None,
    n: Annotated[int, typer.Option(help="Decisions to score; 0 means all.")] = 0,
    samples: Annotated[Path, typer.Option()] = Path("data/samples/eval_subset.jsonl"),
    labels: Annotated[Path, typer.Option()] = Path("data/samples/intent_labels.jsonl"),
    data_dir: Annotated[Path, typer.Option()] = Path("data/raw"),
    recall_budget: Annotated[int, typer.Option(help="Memory tokens per decision.")] = 2000,
    store_budget: Annotated[int, typer.Option(help="Memory store tokens after sleep.")] = 8000,
    sleep_interval: Annotated[
        int, typer.Option(help="Also sleep every N minutes during activity; 0 means never.")
    ] = 0,
    workers: Annotated[int, typer.Option(help="Users replayed in parallel.")] = 8,
    decision_workers: Annotated[
        int,
        typer.Option(
            help="Decisions in flight per user. They never feed back into the memory, so more "
            "than 1 only saves time, which a polled tier (flex) needs."
        ),
    ] = 1,
    model: Annotated[
        str, typer.Option(help="Model that decides; note-taking conditions also write with it.")
    ] = DECISION_MODEL,
    effort: Annotated[
        str | None,
        typer.Option(
            help=f"Reasoning effort of the decision (default {DECISION_EFFORT}). Note-taking "
            "conditions write their notes at the same effort; left out, they keep their own."
        ),
    ] = None,
    prompt_variant: Annotated[
        str, typer.Option(help=f"Decision prompt: {', '.join(VARIANTS)}.")
    ] = "evidence",
) -> None:
    if condition not in CONDITIONS:
        raise typer.BadParameter(f"unknown condition {condition!r}")
    if prompt_variant not in VARIANTS:
        raise typer.BadParameter(f"unknown prompt variant {prompt_variant!r}")
    chosen = read_jsonl(samples)
    if n:
        chosen = subsample_eval(chosen, n)
    users = {s.user_id for s in chosen}
    logs = {u: log for u, log in load_all(data_dir).items() if u in users}

    llm = default_llm()
    cfg = RunConfig(
        recall_budget=recall_budget,
        store_budget=store_budget,
        decision_model=model,
        decision_effort=effort or DECISION_EFFORT,
        prompt_variant=prompt_variant,
        sleep_interval=timedelta(minutes=sleep_interval) if sleep_interval else None,
        decision_workers=decision_workers,
    )
    factory = CONDITIONS[condition]
    memories: dict[str, MemoryModule] = {}

    def make_memory(user: str) -> MemoryModule:
        memories[user] = factory(user, llm, model, effort)
        return memories[user]

    records = run_condition(logs, chosen, make_memory, llm, cfg, workers)
    failures = memory_failures(memories.values())
    stats = memory_stats(memories)

    out = Path("runs") / (name or condition) / "decisions.jsonl"
    write_records(records, out)
    (out.parent / "config.json").write_text(
        json.dumps(
            {
                "condition": condition,
                "n": n,
                "samples": str(samples),
                "samples_fingerprint": fingerprint(chosen),
                "memory_failures": failures,
                "memory_stats": stats,
                # Who wrote the notes, at what effort (None: the memory's own default).
                "memory_model": model,
                "memory_effort": effort,
                "service_tier": None if is_claude(model) else env_value(OPENAI_COMPAT_TIER),
                **cfg.model_dump(mode="json"),
            },
            indent=2,
        )
    )
    history = read_history(samples, data_dir, cfg.sleep_gap)
    typer.echo(
        format_report(summarize(records, read_labels(labels), read_strata(samples), history))
    )
    if failures:
        typer.echo(f"memory failures (unusable or cut-off LLM replies): {failures}")
    if stats:
        typer.echo(format_memory_stats(stats, cfg.store_budget))
    typer.echo(f"records -> {out}  (decision set {fingerprint(chosen)})")


def memory_failures(memories: Iterable[MemoryModule]) -> dict[str, int]:
    """Sum the ``failures`` counters that LLM-backed memory modules keep, by step."""
    total: Counter[str] = Counter()
    for memory in memories:
        total.update(getattr(memory, "failures", None) or {})
    return dict(sorted(total.items()))


def memory_stats(memories: dict[str, MemoryModule]) -> dict[str, dict[str, int]]:
    """Per user, the ``stats`` counters of memory modules that keep them (B, C)."""
    return {
        user: dict(sorted(stats.items()))
        for user, memory in sorted(memories.items())
        if (stats := getattr(memory, "stats", None))
    }


def format_memory_stats(stats: dict[str, dict[str, int]], store_budget: int) -> str:
    """One line saying whether the store budget ever bound, so a null result can be read."""
    sleeps = sum(s.get("sleeps", 0) for s in stats.values())
    over = sum(s.get("sleeps_over_budget", 0) for s in stats.values())
    cut = sum(s.get("items_cut", 0) for s in stats.values())
    bound = sum(1 for s in stats.values() if s.get("sleeps_over_budget", 0))
    peak = max(s.get("peak_store_tokens", 0) for s in stats.values())
    line = (
        f"forgetting: store over its {store_budget}-token budget at {over} of {sleeps} sleeps "
        f"({bound} of {len(stats)} users), {cut} memories cut; peak store {peak} tokens"
    )
    coherence = {
        key: sum(s.get(key, 0) for s in stats.values())
        for key in (
            "reads_during_sleep",
            "stale_reads",
            "evicted_in_use",
            "lost_writes",
            "lost_recalls",
            "aborted_evictions",
            "commits_over_budget",
            "replans",
        )
    }
    if any(coherence.values()):
        line += "\ncoherence: " + ", ".join(f"{k} {v}" for k, v in coherence.items())
    return line


if __name__ == "__main__":
    typer.run(main)
