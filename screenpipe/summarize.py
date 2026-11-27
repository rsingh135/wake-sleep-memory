"""Give each screenpipe event the short summary ProAgentBench events come with.

One cheap call per event that has screen text and lasted long enough to be an activity.
Chatbot sessions are summarized like any other window: the agent sees them as past events,
exactly as it sees the benchmark's. Calls go through the shared :class:`harness.llm.LLM`, so
they are cached and cost-logged under the tag ``screenpipe_summary``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

from harness.llm import DECISION_MODEL, LLM
from screenpipe.loader import Capture

MIN_DURATION = timedelta(seconds=10)
MAX_SUMMARY_CHARS = 200

SYSTEM = (
    "You label what a person is doing on their computer from the text visible in one window. "
    "Answer with one short sentence (at most 20 words) naming the task, in the language of "
    "the screen text, e.g. 'Editing the methods section of a paper in Overleaf.' Describe the "
    "activity, not the content: no names of people, email addresses, phone numbers, account "
    "numbers, passwords or message text. Answer with the sentence only."
)


def summarize(
    captures: Sequence[Capture], llm: LLM, *, min_duration: timedelta = MIN_DURATION
) -> int:
    """Set ``event.summary`` in place. Returns how many events were summarized."""
    done = 0
    for capture in captures:
        event = capture.event
        if not capture.text.strip() or event.end - event.start < min_duration:
            continue
        completion = llm.complete(
            model=DECISION_MODEL,
            system=SYSTEM,
            prompt=(
                f"App: {event.application}\nWindow: {event.window}\nVisible text:\n{capture.text}"
            ),
            max_tokens=128,
            effort="low",
            tag="screenpipe_summary",
        )
        summary = " ".join(completion.text.split())[:MAX_SUMMARY_CHARS]
        if summary:
            event.summary = summary
            done += 1
    return done
