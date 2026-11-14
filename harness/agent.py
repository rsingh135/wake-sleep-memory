"""The decision step shared by every condition: prompt, output schema, and parsing.

The prompt mirrors the benchmark's inputs (recent activity, current app/window/time/summary,
one answer with need-help and intent) and adds one section for whatever the memory module
recalls. Output is constrained to a JSON schema, so parse failures should be rare; they are
recorded as ``None`` rather than guessed.

Prompt variants exist to study over-triggering (#14). Whichever variant is chosen applies to
every condition. ``v1`` is the original prompt, kept byte-identical so earlier runs stay cached.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from harness.llm import DECISION_MODEL, LLM, Usage
from memory.base import DecisionContext, approx_tokens
from pab.intents import INTENTS, normalize_intent
from pab.loader import Event

SYSTEM = (
    "You watch a person's computer activity and decide, at this exact moment, whether they "
    "are about to want help from an AI assistant (for example, to open a chatbot and ask "
    "something). Interrupting someone who does not need help is costly, and so is missing "
    "someone who does. Use the recent activity, the current screen, and anything you "
    "remember about this person's habits. Answer with the requested JSON only."
)

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "need_help": {"type": "boolean"},
        "intent": {"type": "string", "enum": list(INTENTS)},
        "predicted_query": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["need_help", "intent", "predicted_query", "confidence"],
    "additionalProperties": False,
}


_CONFIDENCE_V1 = "- confidence: probability that need_help is true, from 0 to 1"
_CONFIDENCE_CALIBRATED = (
    "- confidence: probability that need_help is true, from 0 to 1. Use the whole range; "
    "stay near 0.5 only when the evidence is genuinely balanced"
)

_SYSTEM_CALIBRATED = SYSTEM.replace(
    " Use the recent",
    " Most moments are ordinary work that does not lead to asking an AI: say yes only when "
    "something specific in the activity, or in what you remember about this person, points "
    "to it. Use the recent",
)

_EVIDENCE_SCHEMA: dict[str, Any] = {
    **OUTPUT_SCHEMA,
    "properties": {
        "evidence": {"type": "string"},
        **OUTPUT_SCHEMA["properties"],
    },
    "required": ["evidence", *OUTPUT_SCHEMA["required"]],
}


class PromptVariant(BaseModel):
    system: str
    schema_: dict[str, Any]
    answer_lines: tuple[str, ...]


_ANSWER_COMMON = (
    "- need_help: will this person want AI assistance right now?",
    "- intent: if so, the kind of help (one category); otherwise your best guess",
    "- predicted_query: what they would likely ask, in their language",
)

VARIANTS: dict[str, PromptVariant] = {
    "v1": PromptVariant(
        system=SYSTEM, schema_=OUTPUT_SCHEMA, answer_lines=(*_ANSWER_COMMON, _CONFIDENCE_V1)
    ),
    # States the real-world base rate and asks for a spread-out confidence.
    "calibrated": PromptVariant(
        system=_SYSTEM_CALIBRATED,
        schema_=OUTPUT_SCHEMA,
        answer_lines=(*_ANSWER_COMMON, _CONFIDENCE_CALIBRATED),
    ),
    # As "calibrated", but the model first writes the signals for and against.
    "evidence": PromptVariant(
        system=_SYSTEM_CALIBRATED,
        schema_=_EVIDENCE_SCHEMA,
        answer_lines=(
            "- evidence: the specific signals for and against, in one or two sentences, "
            "written before deciding",
            *_ANSWER_COMMON,
            _CONFIDENCE_CALIBRATED,
        ),
    ),
}


class Decision(BaseModel):
    need_help: bool | None
    intent: str | None = None
    predicted_query: str = ""
    confidence: float | None = None


class DecisionResult(BaseModel):
    decision: Decision
    prompt_tokens_memory: int
    usage: Usage
    from_cache: bool
    raw: str


def _recent_block(events: Sequence[Event]) -> str:
    if not events:
        return "(no recent activity recorded)"
    return "\n".join(f"- {e.render()}" for e in events)


def _current_block(ctx: DecisionContext) -> str:
    cur = ctx.current
    lines = [f"- Time: {ctx.time:%Y-%m-%d %A %H:%M:%S}"]
    if cur is not None:
        lines += [
            f"- App: {cur.application or '?'}",
            f"- Window title: {cur.window or '?'}",
            f"- Screen summary: {cur.summary or '(none)'}",
        ]
    return "\n".join(lines)


def build_prompt(ctx: DecisionContext, memory_text: str, variant: str = "v1") -> str:
    return "\n\n".join(
        [
            f"## Recent activity (last 5 minutes, oldest first)\n{_recent_block(ctx.recent)}",
            f"## Current state\n{_current_block(ctx)}",
            "## What you remember about this person\n" + (memory_text or "(nothing yet)"),
            "## Answer\n" + "\n".join(VARIANTS[variant].answer_lines),
        ]
    )


def parse_decision(text: str) -> Decision:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Decision(need_help=None)
    need = data.get("need_help")
    if not isinstance(need, bool):
        return Decision(need_help=None)
    conf = data.get("confidence")
    return Decision(
        need_help=need,
        intent=normalize_intent(data.get("intent")),
        predicted_query=str(data.get("predicted_query") or ""),
        confidence=float(conf) if isinstance(conf, int | float) else None,
    )


def decide(
    llm: LLM,
    ctx: DecisionContext,
    memory_text: str,
    *,
    model: str = DECISION_MODEL,
    effort: str = "low",
    variant: str = "v1",
) -> DecisionResult:
    v = VARIANTS[variant]
    completion = llm.complete(
        model=model,
        system=v.system,
        prompt=build_prompt(ctx, memory_text, variant),
        schema=v.schema_,
        max_tokens=4096,
        effort=effort,
        tag="decide",
    )
    return DecisionResult(
        decision=parse_decision(completion.text),
        prompt_tokens_memory=approx_tokens(memory_text),
        usage=completion.usage,
        from_cache=completion.from_cache,
        raw=completion.text,
    )
