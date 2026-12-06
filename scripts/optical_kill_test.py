"""Kill test for optical memory: can a stock vision model read recalled passages from an image
for fewer input tokens than the same passages cost as text?

    uv run --with pillow python scripts/optical_kill_test.py --dry-run
    uv run --with pillow python scripts/optical_kill_test.py [--model M] [--pages 40]
    uv run --with pillow python scripts/optical_kill_test.py --report

A page is what recall shows for one LongMemEval question: the passages dense retrieval picks
from its whole history, PAGE_TOKENS on the harness's ruler, so one page mixes conversations and
dates. Every page gets the same readback
questions in each arm, and all of them are scored by exact match, with no judge:

  number  the number blanked out of a quoted phrase
  name    the same for a capitalised word in mid-sentence
  date    the date and time that label the passage holding a quoted phrase

Arms: ``text`` (the page as text: the ceiling, and what the page costs as text), ``blank`` (no
page: what guessing scores, and what the questions alone cost) and one ``<font>-<px>`` arm per
rendering. Compression is the billed input tokens of the text page over those of the images,
both net of the blank arm.

Decided before the first run: optical memory is worth building only if some rendering costs at
most half the text's tokens (compression of 2 or more) and gets at least 95% as many readback
questions right as the text arm does.

Needs HARNESS_OPENAI_BASE_URL and HARNESS_OPENAI_API_KEY. Calls are appended to
``runs/optical-kill/<model>/calls.jsonl`` and never repeated; spend goes to ``runs/cost.jsonl``.
"""

import argparse
import base64
import io
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, ".")
from harness import optical
from harness.llm import (
    OPENAI_COMPAT_KEY,
    OPENAI_COMPAT_URL,
    Completion,
    CostLog,
    Usage,
    env_value,
)
from longmemeval.conditions import Retrieval
from longmemeval.loader import Instance, load, path_of, split
from memory.base import approx_tokens
from memory.relevance import EmbeddingRelevance

PAGE_TOKENS = 1500  # the share of the 2,000-token recall budget that quotes fill
PATCH = optical.PATCH
FONTS = {
    # Arial, not Helvetica: macOS Helvetica has bitmap sizes that Pillow cannot measure below 8px.
    "arial": "/System/Library/Fonts/Supplemental/Arial.ttf",
    "verdana": "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "menlo": "/System/Library/Fonts/Menlo.ttc",
}
RENDERINGS = [
    *(("arial", px) for px in (6, 7, 8, 9, 10, 12, 14)),
    *(("verdana", px) for px in (8, 10, 12, 14)),
    ("menlo", 8),
]
KINDS = {"number": 4, "name": 3, "date": 3}  # readback questions per page, at most
AT_LEAST = {"number": 3, "name": 1, "date": 2}  # fewer than this and the page is not used
ANCHOR_WORDS = 6  # of the phrase that picks out a passage, for a date question
BEFORE_WORDS = 5  # shown either side of the blank, for a number or name question
AFTER_WORDS = 3
SYSTEM = "You are shown excerpts from past conversations and asked to copy exact details from them."
MAX_OUTPUT_TOKENS = 2048
WAIT_SECONDS = 1800
RETRIEVED = Path("runs/optical-kill/retrieved.json")
PASS_COMPRESSION = 2.0
PASS_RELATIVE_ACCURACY = 0.95


@dataclass(frozen=True)
class Probe:
    kind: str
    question: str
    target: str  # the words (or the date and time) to copy
    key: str  # the one hard token in the target: the number, the name, or the date and time
    position: float  # where in the page the answer sits, 0 = top, 1 = bottom


@dataclass(frozen=True)
class Page:
    id: str
    lines: list[str]
    probes: list[Probe]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def page_lines(instance: Instance, retrieval: Retrieval) -> list[str]:
    """The passages dense retrieval recalls for the question, as the model is shown them."""
    return retrieval.history(instance, PAGE_TOKENS).split("\n")


def _bare(word: str) -> str:
    """Letters and digits only, so "$400." and "400" are the same answer."""
    return "".join(ch for ch in word.lower() if ch.isalnum())


def _normal(text: str) -> list[str]:
    return [b for b in (_bare(w) for w in text.split()) if b]


_LABEL = re.compile(r"^> (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \| \w+: (… )?")
_NUMBER = re.compile(r"\d")
_NAME = re.compile(r"^[A-Z][a-z]{3,}$")
_SENTENCE_END = re.compile(r"[.!?:]$")


def make_probes(page_id: str, lines: list[str]) -> list[Probe]:
    """Readback questions for a page: the same ones for a given page id every time."""
    text = "\n".join(lines)
    lowercase = {_bare(w) for w in text.split() if w[:1].islower()}
    found: dict[str, list[Probe]] = {kind: [] for kind in KINDS}
    for n, line in enumerate(lines):
        label = _LABEL.match(line)
        if not label:
            continue
        position = n / max(1, len(lines) - 1)
        words = line[label.end() :].split()
        if label.group(2) is None and len(words) >= 2 + ANCHOR_WORDS:
            phrase = " ".join(words[2 : 2 + ANCHOR_WORDS])
            if text.count(phrase) == 1 and '"' not in phrase:
                found["date"].append(
                    Probe(
                        "date",
                        "What date and time (YYYY-MM-DD HH:MM) label the passage that contains "
                        f'"{phrase}"?',
                        label.group(1),
                        label.group(1),
                        position,
                    )
                )
        for i in range(BEFORE_WORDS, len(words) - AFTER_WORDS):
            word = words[i].strip(".,;:!?()[]\"'*")
            if _NUMBER.search(word) and len(_bare(word)) >= 2:  # not a list's "1."
                kind = "number"
            elif (
                _NAME.match(word)
                and word.lower() not in lowercase
                and words[i - 1][:1].islower()  # mid-sentence: not after a bullet or heading
                and not _SENTENCE_END.search(words[i - 1].rstrip("*_"))
            ):
                kind = "name"
            else:
                continue
            before = " ".join(words[i - BEFORE_WORDS : i])
            after = " ".join(words[i + 1 : i + 1 + AFTER_WORDS])
            if text.count(before) != 1 or '"' in before + after or not _bare(words[i]):
                continue
            found[kind].append(
                Probe(
                    kind,
                    f'Which one word or number fills the blank in "{before} ____ {after}"?',
                    words[i],
                    _bare(words[i]),
                    position,
                )
            )
    rng = random.Random(page_id)
    chosen: list[Probe] = []
    for kind, wanted in KINDS.items():
        pool = found[kind]
        # One question per passage, so they spread down the page; one per date for dates.
        distinct: dict[Any, Probe] = {}
        for probe in rng.sample(pool, len(pool)):
            distinct.setdefault(probe.target[:10] if kind == "date" else probe.position, probe)
        pool = list(distinct.values())
        chosen += rng.sample(pool, min(wanted, len(pool)))
    rng.shuffle(chosen)
    return chosen


def build_pages(count: int) -> list[Page]:
    """``count`` pages, the same ones each time: candidates are taken in a fixed shuffled order
    until enough of them have every kind of question."""
    instances = sorted(split(load(path_of("s")), "dev"), key=lambda i: i.question_id)
    random.Random(0).shuffle(instances)
    retrieval = Retrieval("retrieval-dense", EmbeddingRelevance())
    # Retrieval embeds a whole history, about ten seconds each, so its output is kept.
    kept = json.loads(RETRIEVED.read_text(encoding="utf-8")) if RETRIEVED.exists() else {}
    pages: list[Page] = []
    for instance in instances:
        if len(pages) == count:
            break
        if instance.question_id not in kept:
            kept[instance.question_id] = page_lines(instance, retrieval)
            RETRIEVED.parent.mkdir(parents=True, exist_ok=True)
            RETRIEVED.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
        lines = kept[instance.question_id]
        probes = make_probes(instance.question_id, lines)
        # A page is kept only if it is nearly full and has enough of every kind of question.
        full = sum(approx_tokens(line) + 1 for line in lines) >= 0.8 * PAGE_TOKENS
        if full and all(sum(p.kind == k for p in probes) >= n for k, n in AT_LEAST.items()):
            pages.append(Page(instance.question_id, lines, probes))
    return sorted(pages, key=lambda p: p.id)


def render(lines: list[str], family: str, px: int) -> list[Image.Image]:
    return optical.render(lines, Path(FONTS[family]), px)


def _data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def request_content(page: Page, arm: str) -> list[dict[str, Any]]:
    questions = "\n".join(f"{n}. {p.question}" for n, p in enumerate(page.probes, 1))
    ask = (
        f"Questions:\n{questions}\n\n"
        f"Reply with one JSON array of {len(page.probes)} strings and nothing else: the answer "
        "to each question in order, copied exactly as written in the excerpts. Use an empty "
        "string for anything you cannot find or cannot read."
    )
    if arm == "blank":
        return [{"type": "input_text", "text": ask}]
    if arm == "text":
        return [{"type": "input_text", "text": f"Conversation excerpts:\n{page.text}\n\n{ask}"}]
    family, px = arm.rsplit("-", 1)
    images = render(page.lines, family, int(px))
    return [
        {"type": "input_text", "text": "Conversation excerpts, in reading order:"},
        *({"type": "input_image", "image_url": _data_url(image)} for image in images),
        {"type": "input_text", "text": ask},
    ]


def parse_answers(text: str, count: int) -> list[str] | None:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        answers = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(answers, list) or len(answers) != count:
        return None
    return [a if isinstance(a, str) else json.dumps(a) for a in answers]


def score(probe: Probe, answer: str) -> dict[str, bool]:
    """``key``: the hard token is in the answer. ``exact``: the answer is that and no more."""
    if probe.kind == "date":
        date, clock = probe.target.split()
        right = date in answer and clock in answer
        return {"key": right, "exact": right}
    said = _normal(answer)
    return {"key": probe.key in said, "exact": said == [probe.key]}


def call(client: Any, model: str, effort: str, tier: str, content: list[dict[str, Any]]):
    response = client.responses.create(
        model=model,
        instructions=SYSTEM,
        input=[{"role": "user", "content": content}],
        max_output_tokens=MAX_OUTPUT_TOKENS,
        temperature=0,
        reasoning={"effort": effort},
        background=True,
        service_tier=tier,
    )
    started = time.monotonic()
    try:
        while response.status in ("queued", "in_progress"):
            if time.monotonic() - started > WAIT_SECONDS:
                raise TimeoutError(f"response {response.id} still {response.status}")
            time.sleep(3)
            response = client.responses.retrieve(response.id)
    except BaseException:
        client.responses.cancel(response.id)
        raise
    if response.status != "completed":
        raise RuntimeError(f"response {response.id} {response.status}: {response.error}")
    return response.output_text or "", response.usage


def arms() -> list[str]:
    return ["text", "blank", *(f"{family}-{px}" for family, px in RENDERINGS)]


def run(model: str, effort: str, tier: str, pages: list[Page], out: Path, workers: int) -> None:
    import openai

    client = openai.OpenAI(
        base_url=env_value(OPENAI_COMPAT_URL), api_key=env_value(OPENAI_COMPAT_KEY), max_retries=6
    )
    cost = CostLog(Path("runs/cost.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["page"], r["arm"]) for r in read_calls(out)}
    todo = [(p, a) for p in pages for a in arms() if (p.id, a) not in done]
    print(f"{len(todo)} calls to make, {len(done)} already made")

    def one(job: tuple[Page, str]) -> None:
        page, arm = job
        content = request_content(page, arm)
        try:
            text, usage = call(client, model, effort, tier, content)
        except Exception as error:
            print(f"failed {page.id} {arm}: {type(error).__name__}: {str(error)[:200]}")
            return
        used = Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        cost.record(Completion(text=text, model=model, usage=used), "optical_kill")
        images = [c for c in content if c["type"] == "input_image"]
        row = {
            "page": page.id,
            "arm": arm,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "images": len(images),
            "reply": text,
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))


def read_calls(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _interval(per_page: list[float], rng: random.Random) -> tuple[float, float]:
    means = sorted(sum(rng.choices(per_page, k=len(per_page))) / len(per_page) for _ in range(2000))
    return means[50], means[1949]


def report(pages: list[Page], out: Path) -> None:
    by_id = {p.id: p for p in pages}
    calls = {(r["page"], r["arm"]): r for r in read_calls(out) if r["page"] in by_id}
    complete = [p for p in pages if all((p.id, a) in calls for a in arms())]
    print(f"{len(complete)} of {len(pages)} pages have every arm\n")
    if not complete:
        return

    def marks(page: Page, arm: str) -> list[dict[str, bool]] | None:
        answers = parse_answers(calls[page.id, arm]["reply"], len(page.probes))
        if answers is None:
            return None
        return [score(p, a) for p, a in zip(page.probes, answers, strict=True)]

    def tokens(arm: str) -> float:
        net = [
            calls[p.id, arm]["input_tokens"] - calls[p.id, "blank"]["input_tokens"]
            for p in complete
        ]
        return sum(net) / len(net)

    text_tokens = tokens("text")
    text_marks = {p.id: marks(p, "text") for p in complete}
    rng = random.Random(0)
    header = (
        f"{'arm':14s} {'tokens':>7s} {'compr':>6s} {'key':>6s} {'95% interval':>15s} "
        f"{'exact':>6s} {'number':>7s} {'name':>6s} {'date':>6s} {'top':>5s} {'mid':>5s} "
        f"{'end':>5s} {'vs text':>8s} {'unparsed':>8s}"
    )
    print(header)
    verdicts: list[tuple[str, float, float]] = []
    text_key = 0.0
    for arm in arms():
        per_page: list[float] = []
        exact: list[bool] = []
        kinds: dict[str, list[bool]] = {k: [] for k in KINDS}
        thirds: dict[int, list[bool]] = {0: [], 1: [], 2: []}
        where_text_right: list[bool] = []
        unparsed = 0
        for page in complete:
            got = marks(page, arm)
            if got is None:
                unparsed += 1
                got = [{"key": False, "exact": False}] * len(page.probes)
            per_page.append(sum(m["key"] for m in got) / len(got))
            for n, (probe, mark) in enumerate(zip(page.probes, got, strict=True)):
                exact.append(mark["exact"])
                kinds[probe.kind].append(mark["key"])
                thirds[min(2, int(probe.position * 3))].append(mark["key"])
                reference = text_marks[page.id]
                if reference and reference[n]["key"]:
                    where_text_right.append(mark["key"])
        key = sum(per_page) / len(per_page)
        low, high = _interval(per_page, rng)
        if arm == "text":
            text_key = key
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        net = tokens(arm) if arm != "blank" else 0.0
        ratio = text_tokens / net if net > 0 else float("nan")
        print(
            f"{arm:14s} {net:7.0f} {ratio:6.2f} {key:6.3f} [{low:.3f}, {high:.3f}] "
            f"{mean(exact):6.3f} {mean(kinds['number']):7.3f} {mean(kinds['name']):6.3f} "
            f"{mean(kinds['date']):6.3f} {mean(thirds[0]):5.2f} {mean(thirds[1]):5.2f} "
            f"{mean(thirds[2]):5.2f} {mean(where_text_right):8.3f} {unparsed:8d}"
        )
        if arm not in ("text", "blank"):
            verdicts.append((arm, ratio, key))
    print(
        "\ntokens: billed input for the page alone (blank arm subtracted). compr: text tokens "
        "over this arm's.\nkey: share of questions whose hard token (number, name, or date and "
        "time) was read right. vs text: the same, on questions the text arm got right."
    )
    passing = [
        (arm, ratio, key)
        for arm, ratio, key in verdicts
        if ratio >= PASS_COMPRESSION and key >= PASS_RELATIVE_ACCURACY * text_key
    ]
    need = PASS_RELATIVE_ACCURACY * text_key
    print(f"\nBar: compression >= {PASS_COMPRESSION} and key >= {need:.3f} (95% of text).")
    if passing:
        best = max(passing, key=lambda v: v[1])
        print(
            f"PASS: {len(passing)} renderings clear it; most compressed is {best[0]} "
            f"({best[1]:.2f}x, key {best[2]:.3f})."
        )
    else:
        print("FAIL: no rendering clears it.")


def dry_run(pages: list[Page], out: Path) -> None:
    samples = out.parent / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    tokens = [sum(approx_tokens(line) + 1 for line in p.lines) for p in pages]
    print(f"{len(pages)} pages, {sum(len(p.probes) for p in pages)} questions")
    for kind in KINDS:
        targets = [p.target for page in pages for p in page.probes if p.kind == kind]
        print(f"  {kind}: {len(targets)}, e.g. {random.Random(1).sample(targets, 12)}")
    print(f"ruler tokens per page: min {min(tokens)}, mean {sum(tokens) / len(tokens):.0f}")
    first = pages[0]
    for family, px in RENDERINGS:
        sizes = [
            sum(i.width * i.height for i in render(p.lines, family, px)) / PATCH**2 for p in pages
        ]
        mean = sum(sizes) / len(sizes)
        print(
            f"{family}-{px}: about {mean:.0f} image tokens per page, expected compression "
            f"{sum(tokens) / len(tokens) / mean:.2f}x on the ruler"
        )
        for n, image in enumerate(render(first.lines, family, px)):
            image.save(samples / f"{first.id}-{family}-{px}-{n}.png")
    print(f"\nsample page {first.id} written to {samples}\n")
    print("\n".join(first.lines[:3]) + "\n")
    for probe in first.probes:
        print(f"[{probe.kind}] {probe.question}\n    -> {probe.target!r} (key {probe.key!r})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--effort", default="minimal")
    parser.add_argument("--tier", default="flex")
    parser.add_argument("--pages", type=int, default=40)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="build and render, call nothing")
    parser.add_argument("--report", action="store_true", help="score the calls already made")
    args = parser.parse_args()
    pages = build_pages(args.pages)
    out = (
        Path("runs/optical-kill") / args.model.replace("/", "_") / "calls-v2.jsonl"
    )  # v1 asked for the words after a phrase
    if args.dry_run:
        dry_run(pages, out)
        return
    if not args.report:
        run(args.model, args.effort, args.tier, pages, out, args.workers)
    report(pages, out)


if __name__ == "__main__":
    main()
