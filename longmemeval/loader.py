"""Download and load LongMemEval (Wu et al., 2024; https://github.com/xiaowu0162/LongMemEval).

Each file holds the same 500 questions with a different chat history ("haystack") behind them:

* ``oracle``: only the sessions that contain the evidence.
* ``s``: about 40 sessions per question, roughly 115k tokens by the authors' count.
* ``m``: about 500 sessions per question.

The files come from the Hugging Face dataset ``xiaowu0162/longmemeval-cleaned``. They are
written under ``data/`` (gitignored): never commit them or text taken from them.

Usage:
    uv run python -m longmemeval.loader --variant oracle
    uv run python -m longmemeval.loader --variant s
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel

REPO_ID = "xiaowu0162/longmemeval-cleaned"
FILES = {
    "oracle": "longmemeval_oracle.json",
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
}
DATA_DIR = Path("data/longmemeval")
QUESTION_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)
_DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"  # e.g. "2023/04/10 (Mon) 23:07"


class Turn(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    has_answer: bool = False  # the dataset's mark for turns that carry the evidence


class Session(BaseModel):
    id: str
    date: datetime
    turns: list[Turn]

    def render(self) -> str:
        head = f"### Session on {self.date:%Y-%m-%d (%a) %H:%M}"
        return "\n".join([head, *(f"{t.role}: {t.content}" for t in self.turns)])


class Instance(BaseModel):
    """One question with its history, sessions oldest first."""

    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: datetime
    sessions: list[Session]
    answer_session_ids: list[str]

    @property
    def abstention(self) -> bool:
        """The history does not hold the answer; the right reply says so."""
        return self.question_id.endswith("_abs")


def parse_date(text: str) -> datetime:
    return datetime.strptime(text, _DATE_FORMAT)


def parse_instance(raw: dict) -> Instance:
    sessions = [
        Session(id=sid, date=parse_date(date), turns=[Turn(**t) for t in turns])
        for sid, date, turns in zip(
            raw["haystack_session_ids"],
            raw["haystack_dates"],
            raw["haystack_sessions"],
            strict=True,
        )
    ]
    # The oracle file lists sessions unsorted; sort is stable, so ties keep the file's order.
    sessions.sort(key=lambda s: s.date)
    return Instance(
        question_id=raw["question_id"],
        question_type=raw["question_type"],
        question=raw["question"],
        answer=str(raw["answer"]),  # a few answers are bare numbers
        question_date=parse_date(raw["question_date"]),
        sessions=sessions,
        answer_session_ids=raw["answer_session_ids"],
    )


def path_of(variant: str, data_dir: Path = DATA_DIR) -> Path:
    if variant not in FILES:
        raise ValueError(f"unknown variant {variant!r}; one of {', '.join(FILES)}")
    return data_dir / FILES[variant]


def load(path: Path) -> list[Instance]:
    with path.open(encoding="utf-8") as f:
        return [parse_instance(raw) for raw in json.load(f)]


def download(variant: str, data_dir: Path = DATA_DIR) -> Path:
    from huggingface_hub import hf_hub_download

    path_of(variant, data_dir)  # validates the variant
    return Path(
        hf_hub_download(REPO_ID, FILES[variant], repo_type="dataset", local_dir=str(data_dir))
    )


def subsample(instances: Sequence[Instance], n: int, seed: int = 0) -> list[Instance]:
    """About ``n`` questions, each type in proportion to its share; all of them if ``n`` is 0.

    Deterministic for a given seed, and the same questions whichever variant is loaded.
    """
    if not n or n >= len(instances):
        return list(instances)
    by_type: dict[str, list[Instance]] = defaultdict(list)
    for inst in sorted(instances, key=lambda i: i.question_id):
        by_type[inst.question_type].append(inst)
    rng = random.Random(seed)
    chosen: list[Instance] = []
    for qtype in sorted(by_type):
        group = by_type[qtype]
        chosen += rng.sample(group, max(1, round(n * len(group) / len(instances))))
    return sorted(chosen, key=lambda i: i.question_id)


DEV_SIZE = 150
SPLITS = ("dev", "test", "all")


def split(instances: Sequence[Instance], name: str) -> list[Instance]:
    """``dev``: the 150 questions everything is developed and tuned on. ``test``: the other
    350, held out for final runs. The same questions whichever variant is loaded."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; one of {', '.join(SPLITS)}")
    if name == "all":
        return list(instances)
    dev = {i.question_id for i in subsample(instances, DEV_SIZE)}
    return [i for i in instances if (i.question_id in dev) == (name == "dev")]


def fingerprint(instances: Sequence[Instance]) -> str:
    """Short hash of the question ids, so runs can be checked to use the same set."""
    blob = "\n".join(sorted(i.question_id for i in instances))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def main(
    variant: Annotated[str, typer.Option(help=f"One of: {', '.join(FILES)}")] = "oracle",
    data_dir: Annotated[Path, typer.Option()] = DATA_DIR,
) -> None:
    path = download(variant, data_dir)
    instances = load(path)
    counts: dict[str, int] = defaultdict(int)
    for inst in instances:
        counts[inst.question_type] += 1
    sessions = sorted(len(i.sessions) for i in instances)
    typer.echo(f"{path}: {len(instances)} questions (set {fingerprint(instances)})")
    typer.echo(
        f"  sessions per question: median {sessions[len(sessions) // 2]}, max {sessions[-1]}"
    )
    typer.echo(f"  abstention questions: {sum(i.abstention for i in instances)}")
    for qtype in QUESTION_TYPES:
        typer.echo(f"  {qtype}: {counts[qtype]}")


if __name__ == "__main__":
    typer.run(main)
