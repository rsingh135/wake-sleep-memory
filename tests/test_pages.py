"""Memory as pages: sleep files notes by subject, recall shows whole pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest

from harness.llm import Completion, Usage
from memory.base import DecisionContext, approx_tokens
from memory.pages import MORE_ON_PAGE, OTHER_NOTES, PagesMemory

DAY = datetime(2023, 5, 1, 9)
# One conversation each; the first sentence becomes the note.
TURNS = [
    "Yoga class on Monday with Ana. It was the first one.",
    "The user bought a red kettle. It cost 40 dollars.",
    "Second stretching session went well. The studio is by the river.",
    "The user adopted a grey cat. The cat is called Miso.",
    "Third time on the mat this month. Ana corrected the posture.",
]
SUBJECT = {"Yoga": "Yoga classes", "stretching": "Yoga classes", "mat": "Yoga classes"}


@dataclass(frozen=True)
class Turn:
    start: datetime
    text: str

    def render(self) -> str:
        return self.text

    @property
    def query_text(self) -> str:
        return self.text


class Clerk:
    """Writes the first sentence of each batch as a note, and files notes by keyword."""

    def __init__(self, filing: str | None = None, opens: list[str] | None = None) -> None:
        self.filing, self.opens = filing, opens or []
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, model, system, prompt, tag="", **_):
        self.calls.append((tag, prompt))
        if tag == "pages_file":
            if self.filing is not None:
                return Completion(text=self.filing, model=model, usage=Usage())
            new = prompt.split("## New notes\n")[1].split("\n\n## Task")[0]
            filed = []
            for line in new.splitlines():
                note_id, text = line[1:].split("] ", 1)
                pages = [page for word, page in SUBJECT.items() if word in text][:1]
                filed.append({"id": note_id, "pages": pages})
            return Completion(text=json.dumps({"filed": filed}), model=model, usage=Usage())
        if tag == "pages_navigate":
            return Completion(text=json.dumps({"open": self.opens}), model=model, usage=Usage())
        new = prompt.split("## New activity (oldest first)\n")[1].split("\n\n## Task")[0]
        note = new.splitlines()[0].removeprefix("- ").split(".")[0]
        ops = {"operations": [{"op": "ADD", "id": "", "text": note}]}
        return Completion(text=json.dumps(ops), model=model, usage=Usage())


def remember(llm: Clerk, budget: int = 10**6, **kw) -> PagesMemory:
    memory = PagesMemory(llm, policy="oldest", purpose="chat", archive=True, **kw)
    for k, text in enumerate(TURNS):
        at = DAY + timedelta(days=k)
        memory.observe(Turn(at, text))
        memory.consolidate(at + timedelta(hours=1), budget)
    return memory


def ask(memory: PagesMemory, question: str, budget: int = 400) -> str:
    return memory.recall(DecisionContext("u", DAY + timedelta(days=30), [], query=question), budget)


def notes_of(out: str) -> list[str]:
    return [line for line in out.splitlines() if not line.startswith("> ")]


def test_sleep_files_each_new_note_once_and_reuses_a_page() -> None:
    llm = Clerk()
    memory = remember(llm)
    assert memory.pages == {"Yoga classes": ["m1", "m3", "m5"]}
    filings = [prompt for tag, prompt in llm.calls if tag == "pages_file"]
    assert len(filings) == len(TURNS) and memory.stats["notes_filed"] == len(TURNS)
    # Each call offers only the note written since the last sleep, and the pages so far.
    assert "[m3] Second stretching session went well" in filings[2]
    assert "[m1]" not in filings[2] and "- Yoga classes (1 notes)" in filings[2]


def test_recall_shows_the_whole_page_of_the_best_note_oldest_first() -> None:
    memory = remember(Clerk())
    out = notes_of(ask(memory, "How many yoga classes did I take?"))
    # Only the first note is worded like the question; the page brings the other two.
    assert out[:4] == [
        "### Yoga classes",
        "- Yoga class on Monday with Ana",
        "- Second stretching session went well",
        "- Third time on the mat this month",
    ]
    assert out[4] == f"### {OTHER_NOTES}"
    assert {i.text for i in memory.last_shown} >= {"Third time on the mat this month"}


def test_a_single_note_ranked_above_a_page_is_taken_before_it() -> None:
    memory = remember(Clerk())
    out = notes_of(ask(memory, "What colour is the kettle the user bought?"))
    assert out[:2] == [f"### {OTHER_NOTES}", "- The user bought a red kettle"]
    # At a budget for one note the kettle is what is shown, not the page.
    assert notes_of(ask(memory, "What colour is the kettle the user bought?", 24)) == out[:2]


def test_a_page_keeps_a_note_the_store_evicted_and_drops_one_wake_deleted() -> None:
    memory = remember(Clerk(), budget=12)
    assert len(memory.items) < len(TURNS) and memory.archived  # the store evicted
    out = notes_of(ask(memory, "How many yoga classes did I take?"))
    assert out[1:4] == [
        "- Yoga class on Monday with Ana",
        "- Second stretching session went well",
        "- Third time on the mat this month",
    ]
    gone = next(i for i in (*memory.items, *memory.archived) if i.id == "m3")
    (memory.items if gone in memory.items else memory.archived).remove(gone)
    assert "- Second stretching session went well" not in ask(memory, "yoga classes")


def test_recall_stays_within_its_budget_and_a_long_page_is_shown_in_part() -> None:
    memory = remember(Clerk(), note_share=0.5)
    question = "How many yoga classes did I take?"
    for budget in (20, 30, 40, 60, 90, 400):
        assert approx_tokens(ask(memory, question, budget)) <= budget
    # Room for one note of the page: the best-ranked one, and a line for the other two.
    assert notes_of(ask(memory, question, 30)) == [
        "### Yoga classes",
        "- Yoga class on Monday with Ana",
        MORE_ON_PAGE.format(n=2),
    ]
    assert MORE_ON_PAGE.format(n=2) not in ask(memory, question, 400)


def test_a_page_of_one_note_is_shown_as_a_single_note() -> None:
    filing = json.dumps({"filed": [{"id": "m2", "pages": ["Red kettle"]}]})
    memory = remember(Clerk(filing=filing))
    assert memory.pages == {"Red kettle": ["m2"]}
    out = notes_of(ask(memory, "What colour is the kettle?"))
    assert out[0] == f"### {OTHER_NOTES}" and "### Red kettle" not in out


def test_an_unusable_filing_reply_leaves_the_notes_to_be_offered_again() -> None:
    llm = Clerk(filing="sorry, no JSON here")
    memory = remember(llm)
    assert memory.pages == {} and memory.failures["file"] == len(TURNS)
    last = [prompt for tag, prompt in llm.calls if tag == "pages_file"][-1]
    assert all(f"[m{k}]" in last for k in range(1, 6))
    # Without pages recall is the plain notes, under no heading but the catch-all.
    assert notes_of(ask(memory, "yoga"))[0] == f"### {OTHER_NOTES}"


def test_titles_differing_in_case_or_spacing_are_one_page() -> None:
    filing = json.dumps(
        {
            "filed": [
                {"id": "m1", "pages": ["Yoga  Classes"]},
                {"id": "m3", "pages": ["yoga classes"]},
                {"id": "m9", "pages": ["Nowhere"]},  # not a note on offer: ignored
            ]
        }
    )
    memory = remember(Clerk(filing=filing))
    assert memory.pages == {"Yoga Classes": ["m1", "m3"]}


def test_the_model_can_open_pages_from_the_index_first() -> None:
    llm = Clerk(opens=["yoga classes", "No such page"])
    memory = remember(llm, navigate=2)
    out = notes_of(ask(memory, "What colour is the kettle?"))
    # The kettle note ranks first, but the opened page is laid out before it.
    assert out[0] == "### Yoga classes" and "- The user bought a red kettle" in out
    asked = [prompt for tag, prompt in llm.calls if tag == "pages_navigate"]
    assert len(asked) == 1 and "- Yoga classes (3 notes)" in asked[0]
    assert memory.stats["pages_opened"] == 1


def test_pages_need_the_archive_and_the_conditions_are_registered() -> None:
    from longmemeval.conditions import CONDITIONS

    with pytest.raises(ValueError, match="archive"):
        PagesMemory(Clerk(), policy="oldest", purpose="chat")
    for name in (
        "memory-lru-archive-dense-record-pages",
        "memory-lru-archive-dense-record-pages-nav",
    ):
        assert CONDITIONS[name](Clerk(), "m", 1000).name == name
