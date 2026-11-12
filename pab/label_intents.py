"""Label each positive sample's real query with one intent category, once, for all conditions.

The dataset has no intent labels, so a single fixed LLM pass maps the user's actual query to
the 14-class taxonomy. Every condition is scored against this same file; spot-check it by hand.

Usage:
    uv run python -m pab.label_intents [--samples data/samples/eval_subset.jsonl]
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import typer

from harness.llm import LLM, SLEEP_MODEL, default_llm
from pab.intents import INTENTS, normalize_intent
from pab.samples import DecisionSample, read_jsonl

SYSTEM = (
    "You classify a request that a person typed into an AI chatbot into exactly one category "
    "describing the kind of help they wanted. Requests may be in Chinese or English. Answer "
    "with the requested JSON only."
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)}},
    "required": ["intent"],
    "additionalProperties": False,
}


def label_query(llm: LLM, query: str) -> str:
    completion = llm.complete(
        model=SLEEP_MODEL,
        system=SYSTEM,
        prompt=f"Categories: {', '.join(INTENTS)}\n\nRequest:\n{query.strip()[:2000]}",
        schema=SCHEMA,
        max_tokens=1024,
        effort="low",
        tag="label_intent",
    )
    try:
        return normalize_intent(json.loads(completion.text).get("intent"))
    except json.JSONDecodeError:
        return "Uncategorized"


def label_samples(llm: LLM, samples: list[DecisionSample], workers: int = 8) -> dict[str, str]:
    positives = [s for s in samples if s.need_help and s.query]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        intents = list(pool.map(lambda s: label_query(llm, s.query or ""), positives))
    return {s.sample_id: i for s, i in zip(positives, intents, strict=True)}


def read_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["sample_id"]: r["intent"] for r in rows}


def main(
    samples: Annotated[Path, typer.Option(help="Samples to label.")] = Path(
        "data/samples/eval_subset.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Output JSONL of labels.")] = Path(
        "data/samples/intent_labels.jsonl"
    ),
) -> None:
    labels = read_labels(out) | label_samples(default_llm(), read_jsonl(samples))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for sample_id, intent in sorted(labels.items()):
            f.write(json.dumps({"sample_id": sample_id, "intent": intent}) + "\n")
    counts: dict[str, int] = {}
    for intent in labels.values():
        counts[intent] = counts.get(intent, 0) + 1
    for intent, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        typer.echo(f"{n:5d}  {intent}")


if __name__ == "__main__":
    typer.run(main)
