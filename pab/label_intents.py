"""Label each positive sample's real query with one intent category, once, for all conditions.

The dataset has no intent labels, so a single fixed LLM pass maps the best available evidence
(the typed query, else the conversation, else the reply, else the chat window title) to the
14-class taxonomy. Each label records its source. Every condition is scored against this same
file; spot-check it by hand.

Usage:
    uv run python -m pab.label_intents [--samples data/samples/eval_subset.jsonl]
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel

from harness.llm import LLM, SLEEP_MODEL, default_llm
from pab.intents import INTENTS, normalize_intent
from pab.samples import DecisionSample, read_jsonl

SYSTEM = (
    "You classify what a person wanted from an AI chatbot into exactly one category. You "
    "are given the best available evidence: their typed request, the conversation, the "
    "assistant's reply, or only the chat window's title. Text may be Chinese or English. "
    "Use Uncategorized only when the evidence says nothing about the task. Answer with the "
    "requested JSON only."
)

_EVIDENCE_HEADER = {
    "query": "The person's request",
    "conversation": "The conversation",
    "response": "The assistant's reply",
    "window": "The chat window's title",
}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)}},
    "required": ["intent"],
    "additionalProperties": False,
}


def label_evidence(llm: LLM, text: str, kind: str) -> str:
    header = _EVIDENCE_HEADER[kind]
    completion = llm.complete(
        model=SLEEP_MODEL,
        system=SYSTEM,
        prompt=f"Categories: {', '.join(INTENTS)}\n\n{header}:\n{text.strip()[:3000]}",
        schema=SCHEMA,
        max_tokens=1024,
        effort="low",
        tag="label_intent",
    )
    try:
        return normalize_intent(json.loads(completion.text).get("intent"))
    except json.JSONDecodeError:
        return "Uncategorized"


class IntentLabel(BaseModel):
    sample_id: str
    intent: str
    source: str


def label_samples(
    llm: LLM, samples: list[DecisionSample], workers: int = 8
) -> dict[str, IntentLabel]:
    positives = [s for s in samples if s.need_help and s.intent_evidence]

    def one(s: DecisionSample) -> IntentLabel:
        kind = s.intent_evidence_kind or "query"
        intent = label_evidence(llm, s.intent_evidence or "", kind)
        return IntentLabel(sample_id=s.sample_id, intent=intent, source=kind)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {lab.sample_id: lab for lab in pool.map(one, positives)}


def read_labels(path: Path) -> dict[str, IntentLabel]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {
            lab.sample_id: lab
            for lab in (IntentLabel.model_validate_json(line) for line in f if line.strip())
        }


def main(
    samples: Annotated[Path, typer.Option(help="Samples to label.")] = Path(
        "data/samples/eval_subset.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Output JSONL of labels.")] = Path(
        "data/samples/intent_labels.jsonl"
    ),
) -> None:
    chosen = read_jsonl(samples)
    labels = label_samples(default_llm(), chosen)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for _, lab in sorted(labels.items()):
            f.write(lab.model_dump_json() + "\n")

    n_pos = sum(s.need_help for s in chosen)
    typer.echo(f"labeled {len(labels)} of {n_pos} positives; by evidence source:")
    for source, n in Counter(lab.source for lab in labels.values()).most_common():
        typer.echo(f"{n:5d}  {source}")
    typer.echo("by intent:")
    for intent, n in Counter(lab.intent for lab in labels.values()).most_common():
        typer.echo(f"{n:5d}  {intent}")


if __name__ == "__main__":
    typer.run(main)
