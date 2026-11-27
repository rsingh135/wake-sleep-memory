"""Condition A: Claude's native memory tool, the baseline for what Claude Code does today.

The model manages a ``/memories`` directory of files through the client-side memory tool
(``memory_20250818``), with ``/memories/MEMORY.md`` as a short index pointing to topic files.

* **Store**: an in-memory ``path -> text`` map per user (:class:`MemoryStore`) that implements
  the tool's six commands with the reference replies, confined to ``/memories``.
* **Wake** (``observe``): events are buffered; every ``batch_size`` events ``DECISION_MODEL``
  (the same cheap model as B's extraction) runs a tool loop over the rendered batch and writes
  whatever memories it wants. Memory lags the activity by up to one batch.
* **Sleep** (``consolidate``): buffered events are processed first, then ``SLEEP_MODEL`` runs a
  "reorganize your memory" loop told the token budget. Afterwards MEMORY.md is cut to its first
  200 lines and, if the store is still over budget, files are dropped from the end of the recall
  order (files the index does not list first, then the last-listed; MEMORY.md last). Sleep is
  skipped when nothing changed since the last one and the store already fits.
* **Recall**: MEMORY.md, then the files it lists in index order, then any others, as whole lines
  within the budget. This deviates from Claude Code, where the model opens files on demand: the
  decision prompt must stay identical across conditions (see :mod:`harness.agent`), so the
  decision model sees the store up front instead of browsing it.
* Loops that are cut off, refused or hit ``max_turns`` are counted in ``failures``.

The instructions about what to remember match Condition B's (task-to-help habits in the
activity's language, no timing statistics or one-off details), so A and B differ in memory
mechanism, not in what they are asked to keep.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Any

from harness.llm import DECISION_MODEL, LLM, SLEEP_MODEL
from memory.base import DecisionContext, approx_tokens, truncate_lines
from pab.loader import Event

ROOT = "/memories"
INDEX = f"{ROOT}/MEMORY.md"
INDEX_LINES = 200
MEMORY_TOOL: dict[str, Any] = {"type": "memory_20250818", "name": "memory"}

_SYSTEM = (
    "You keep a memory of one person's computer habits, for an assistant that must decide "
    "when this person is about to want help from an AI chatbot and what help. Memories are "
    "task-to-help habits: what kind of work leads them to ask an AI and what they ask for "
    "(e.g. '在WPS写报告时，常请AI润色或翻译'), and what work they do without asking (e.g. "
    "'edits spreadsheets in Excel without AI help'). Never record timing statistics (times of "
    "day, how often, how long ago) or one-off details such as a single file, page or question. "
    "Write each memory in the same language as the activity it comes from (Chinese activity "
    "gives a Chinese memory), keeping app names and key task words exactly as they appear; "
    "never translate them.\n\n"
    f"Your memory is the {ROOT} directory. Keep {INDEX} as a short index (at most "
    f"{INDEX_LINES} lines), one line per topic file saying what it holds, and put the habits "
    "themselves in the topic files. The assistant is shown MEMORY.md and then the files in the "
    "order it lists them, only as much as fits its budget, so list the most useful files first."
)

_WAKE_TASK = (
    "Update your memory with any task-to-help habit this activity shows: edit or create topic "
    "files and keep MEMORY.md's index in step. If it teaches nothing new, change nothing."
)


class ToolError(Exception):
    pass


def _size(n: int) -> str:
    """Human-readable size as the reference memory tool prints it (e.g. 512B, 2K, 1.5K)."""
    if n == 0:
        return "0B"
    units = ["B", "K", "M", "G"]
    i = min((n.bit_length() - 1) // 10, len(units) - 1)
    size = n / 1024**i
    return f"{int(size)}{units[i]}" if size == int(size) else f"{size:.1f}{units[i]}"


def _split(text: str) -> list[str]:
    """Lines without the empty tail a trailing newline leaves."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _arg(inp: dict[str, Any], name: str, kind: type = str) -> Any:
    value = inp.get(name)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ToolError(f"Error: Missing or invalid `{name}` parameter.")
    return value


class MemoryStore:
    """The files behind one user's ``/memories`` directory. Directories exist implicitly."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.version = 0  # bumped by every successful change

    def run(self, block: dict[str, Any]) -> dict[str, Any]:
        """Execute one ``tool_use`` block; the matching ``tool_result`` block."""
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.get("id")}
        try:
            if block.get("name") != MEMORY_TOOL["name"]:
                raise ToolError(f"Error: Unknown tool {block.get('name')!r}.")
            inp = block.get("input")
            result["content"] = self._dispatch(inp if isinstance(inp, dict) else {})
        except ToolError as e:
            result["content"] = str(e)
            result["is_error"] = True
        return result

    def _dispatch(self, inp: dict[str, Any]) -> str:
        command = inp.get("command")
        handler = {
            "view": self._view,
            "create": self._create,
            "str_replace": self._str_replace,
            "insert": self._insert,
            "delete": self._delete,
            "rename": self._rename,
        }.get(command)
        if handler is None:
            raise ToolError(f"Error: Unknown command {command!r}.")
        return handler(inp)

    # --- paths ----------------------------------------------------------------------------

    @staticmethod
    def _path(raw: Any) -> str:
        if not isinstance(raw, str):
            raise ToolError("Error: Missing or invalid `path` parameter.")
        parts = raw.split("/")
        if (
            "\\" in raw
            or re.search(r"%(2e|2f|5c)", raw, re.IGNORECASE)
            or parts[:2] != ["", "memories"]
            or ".." in parts
        ):
            raise ToolError(f"Error: Path must be {ROOT} or under it, got: {raw}")
        rest = [p for p in parts[2:] if p not in ("", ".")]
        return "/".join([ROOT, *rest])

    def _under(self, path: str) -> list[str]:
        return [f for f in self.files if f.startswith(path + "/")]

    def _is_dir(self, path: str) -> bool:
        return path == ROOT or bool(self._under(path))

    def _file(self, raw: Any) -> str:
        path = self._path(raw)
        if path not in self.files:
            if self._is_dir(path):
                raise ToolError(f"Error: The path {path} is not a file.")
            raise ToolError(f"The path {raw} does not exist. Please provide a valid path.")
        return path

    def _check_new(self, path: str) -> None:
        """``path`` may hold a file: not the root, not a directory, no file as an ancestor."""
        if path == ROOT or self._under(path):
            raise ToolError(f"Error: The path {path} is a directory.")
        parts = path.split("/")
        for i in range(3, len(parts)):
            if "/".join(parts[:i]) in self.files:
                raise ToolError(f"Error: {'/'.join(parts[:i])} is a file, not a directory.")

    # --- commands -------------------------------------------------------------------------

    def _view(self, inp: dict[str, Any]) -> str:
        raw = inp.get("path")
        path = self._path(raw)
        if path in self.files:
            lines = _split(self.files[path])
            start = 1
            if (r := inp.get("view_range")) is not None:
                if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) for x in r)):
                    raise ToolError(
                        "Error: `view_range` must be [start, end] (end -1: to the end)."
                    )
                start = max(1, r[0])
                lines = lines[start - 1 : len(lines) if r[1] == -1 else r[1]]
            numbered = [f"{start + i:6d}\t{line}" for i, line in enumerate(lines)]
            return f"Here's the content of {path} with line numbers:\n" + "\n".join(numbered)
        if not self._is_dir(path):
            raise ToolError(f"The path {raw} does not exist. Please provide a valid path.")
        # (relative parts, is_dir) -> bytes, for entries at most two levels below ``path``
        sizes: Counter[tuple[tuple[str, ...], bool]] = Counter()
        total = 0
        for f in self._under(path):
            n = len(self.files[f].encode())
            total += n
            parts = tuple(f[len(path) + 1 :].split("/"))
            if any(p.startswith(".") for p in parts):
                continue
            for depth in range(1, min(len(parts), 2) + 1):
                sizes[parts[:depth], depth < len(parts)] += n
        lines = [f"{_size(total)}\t{path}"]
        for (parts, is_dir), n in sorted(sizes.items()):
            lines.append(f"{_size(n)}\t{path}/{'/'.join(parts)}{'/' if is_dir else ''}")
        return (
            f"Here're the files and directories up to 2 levels deep in {path}, excluding hidden "
            "items and node_modules:\n" + "\n".join(lines)
        )

    def _create(self, inp: dict[str, Any]) -> str:
        path = self._path(inp.get("path"))
        text = _arg(inp, "file_text")
        self._check_new(path)
        self.files[path] = text
        self.version += 1
        return f"File created successfully at: {path}"

    def _str_replace(self, inp: dict[str, Any]) -> str:
        path = self._file(inp.get("path"))
        old = _arg(inp, "old_str")
        new = inp.get("new_str") or ""
        if not isinstance(new, str):
            raise ToolError("Error: Missing or invalid `new_str` parameter.")
        content = self.files[path]
        count = content.count(old) if old else 0
        if count == 0:
            raise ToolError(
                f"No replacement was performed, old_str `{old}` did not appear verbatim in {path}."
            )
        if count > 1:
            at, lines = 0, []
            while (at := content.find(old, at)) != -1:
                lines.append(str(content[:at].count("\n") + 1))
                at += 1
            raise ToolError(
                f"No replacement was performed. Multiple occurrences of old_str `{old}` in lines: "
                f"{', '.join(lines)}. Please ensure it is unique"
            )
        self.files[path] = content.replace(old, new)
        self.version += 1
        return "The memory file has been edited."

    def _insert(self, inp: dict[str, Any]) -> str:
        path = self._file(inp.get("path"))
        n = _arg(inp, "insert_line", int)
        text = _arg(inp, "insert_text")
        lines = _split(self.files[path])
        if not 0 <= n <= len(lines):
            raise ToolError(
                f"Error: Invalid `insert_line` parameter: {n}. It should be within the range of "
                f"lines of the file: [0, {len(lines)}]"
            )
        lines.insert(n, text.rstrip("\n"))
        self.files[path] = "\n".join(lines) + "\n"
        self.version += 1
        return f"The file {path} has been edited."

    def _delete(self, inp: dict[str, Any]) -> str:
        raw = inp.get("path")
        path = self._path(raw)
        if path == ROOT:
            raise ToolError(f"Error: Cannot delete the {ROOT} directory itself")
        doomed = [path] if path in self.files else self._under(path)
        if not doomed:
            raise ToolError(f"The path {raw} does not exist. Please provide a valid path.")
        for f in doomed:
            del self.files[f]
        self.version += 1
        return f"Successfully deleted {path}"

    def _rename(self, inp: dict[str, Any]) -> str:
        old, new = self._path(inp.get("old_path")), self._path(inp.get("new_path"))
        if old == ROOT:
            raise ToolError(f"Error: Cannot rename the {ROOT} directory itself")
        moving = [old] if old in self.files else self._under(old)
        if not moving:
            raise ToolError(f"The path {old} does not exist. Please provide a valid path.")
        if new in self.files or self._is_dir(new):
            raise ToolError(f"Error: The destination {new} already exists")
        if new.startswith(old + "/"):
            raise ToolError(f"Error: Cannot move {old} into itself")
        self._check_new(new)
        for f in moving:
            self.files[new + f[len(old) :]] = self.files.pop(f)
        self.version += 1
        return f"Successfully renamed {old} to {new}"


def _lines(events: list[Event]) -> str:
    return "\n".join(f"- {e.render()}" for e in events)


class NativeMemory:
    name = "native"

    def __init__(self, llm: LLM, batch_size: int = 50, max_turns: int = 8) -> None:
        if not callable(getattr(llm, "converse", None)):
            raise TypeError(
                "Condition native runs a tool-use loop and needs an LLM with converse() "
                "(harness.llm.AnthropicLLM); got " + type(llm).__name__
            )
        self._llm: Any = llm
        self._batch_size = batch_size
        self._max_turns = max_turns
        self._buffer: list[Event] = []
        self.store = MemoryStore()
        self._slept_version = 0
        # Cut-off, refused or over-long tool loops, by step, so pilots can report them.
        self.failures: Counter[str] = Counter()

    # --- order and size -----------------------------------------------------------------

    def _order(self) -> list[str]:
        """MEMORY.md, then files it mentions (first mention first), then the rest by path."""
        index = self.store.files.get(INDEX, "")
        listed: list[tuple[int, str]] = []
        rest: list[str] = []
        for path in sorted(self.store.files):
            if path == INDEX:
                continue
            rel = re.escape(path[len(ROOT) + 1 :])
            hit = re.search(rf"(?<![\w./-])(?:{re.escape(ROOT)}/)?{rel}(?![\w.-])", index, re.A)
            if hit:
                listed.append((hit.start(), path))
            else:
                rest.append(path)
        head = [INDEX] if INDEX in self.store.files else []
        return head + [p for _, p in sorted(listed)] + rest

    def _render(self, paths: list[str]) -> list[str]:
        out: list[str] = []
        for path in paths:
            out.append(f"[{path}]")
            out += [line for line in self.store.files[path].splitlines() if line.strip()]
        return out

    @property
    def store_tokens(self) -> int:
        """Tokens of the whole store as recall renders it (recall at this budget shows it all)."""
        return sum(approx_tokens(line) + 1 for line in self._render(self._order()))

    # --- the tool loop ------------------------------------------------------------------

    def _loop(self, *, model: str, prompt: str, effort: str, tag: str, max_tokens: int) -> bool:
        """Run the memory tool until the model stops; False if cut off, refused or capped."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        for _ in range(self._max_turns):
            turn = self._llm.converse(
                model=model,
                system=_SYSTEM,
                messages=messages,
                tools=[MEMORY_TOOL],
                max_tokens=max_tokens,
                effort=effort,
                tag=tag,
            )
            if turn.stop_reason != "tool_use":
                return turn.stop_reason in (None, "end_turn")
            results = [self.store.run(b) for b in turn.content if b.get("type") == "tool_use"]
            if not results:
                return False
            messages = [
                *messages,
                {"role": "assistant", "content": turn.content},
                {"role": "user", "content": results},
            ]
        return False

    # --- wake ---------------------------------------------------------------------------

    def observe(self, event: Event) -> None:
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size:
            self._wake()

    def _wake(self) -> None:
        if not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        prompt = f"## New activity (oldest first)\n{_lines(batch)}\n\n## Task\n{_WAKE_TASK}"
        if not self._loop(
            model=DECISION_MODEL, prompt=prompt, effort="low", tag="native_wake", max_tokens=4096
        ):
            self.failures["wake"] += 1

    # --- sleep --------------------------------------------------------------------------

    def consolidate(self, now: datetime, budget_tokens: int) -> None:
        self._wake()
        if not self.store.files or (
            self.store.version == self._slept_version and self.store_tokens <= budget_tokens
        ):
            return  # nothing to reorganize: skip the call instead of re-billing the same store
        prompt = (
            "## Task\n"
            "Reorganize your memory: merge duplicates, generalize repeated observations into "
            "habits, fix contradictions (newer evidence wins), and drop timing statistics and "
            f"one-off details. Rewrite {INDEX} as an index of at most {INDEX_LINES} lines, most "
            "useful files first. Keep each memory in its own language; do not translate. The "
            f"whole {ROOT} directory must fit in {budget_tokens} tokens (about four English "
            "characters or one Chinese character per token); it now uses about "
            f"{self.store_tokens}. Shorter is better. Whatever is over budget will be cut: "
            "files the index does not list first, then the last-listed."
        )
        if not self._loop(
            model=SLEEP_MODEL,
            prompt=prompt,
            effort="medium",
            tag="native_sleep",
            max_tokens=2 * budget_tokens + 2048,  # room for CJK-heavy rewrites
        ):
            self.failures["sleep"] += 1
        self._fit(budget_tokens)
        self._slept_version = self.store.version

    def _fit(self, budget_tokens: int) -> None:
        files = self.store.files
        if INDEX in files:
            files[INDEX] = "".join(files[INDEX].splitlines(keepends=True)[:INDEX_LINES])
        order = self._order()
        while self.store_tokens > budget_tokens and len(order) > 1:
            del files[order.pop()]
        if order and self.store_tokens > budget_tokens:
            (last,) = order
            room = budget_tokens - approx_tokens(f"[{last}]") - 1
            files[last] = truncate_lines(files[last].splitlines(), max(room, 0))
            if not files[last].strip():
                del files[last]

    # --- recall -------------------------------------------------------------------------

    def recall(self, ctx: DecisionContext, budget_tokens: int) -> str:
        if not self.store.files:
            return ""
        return truncate_lines(self._render(self._order()), budget_tokens)
