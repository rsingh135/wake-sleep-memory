"""Answer a LongMemEval run's questions again, past the response cache, to see how much a
score moves from one draw to the next. Notes still come from the cache, so only the answers
are paid for; the new answers go to their own cache file and can be read back from it.

    uv run --extra optical --extra embed python scripts/rerun_answers.py \\
        runs/<run> runs/<run>-rerun [--note-effort minimal]

The condition, model, split, effort and budgets are read from the run's config.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from harness.llm import ResponseCache, RoutingLLM
from longmemeval.conditions import CONDITIONS
from longmemeval.loader import DATA_DIR, fingerprint, load, path_of, split
from longmemeval.run import run


class FreshAnswers:
    """An LLM that looks up answers in its own cache and everything else in the shared one."""

    def __init__(self, cache: Path) -> None:
        self._shared, self._fresh = RoutingLLM(), RoutingLLM()
        self._fresh._cache = ResponseCache(cache)

    def complete(self, **kwargs):
        llm = self._fresh if kwargs.get("tag") == "lme_answer" else self._shared
        return llm.complete(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the run to answer again")
    parser.add_argument("out", type=Path, help="directory for the new run")
    parser.add_argument("--note-effort", help="effort the notes were written at, if not the run's")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    config = json.loads((args.source / "config.json").read_text())
    instances = split(load(path_of(config["variant"], DATA_DIR)), config["split"])
    if fingerprint(instances) != config["questions_fingerprint"]:
        raise SystemExit("the questions on disk are not the ones the run answered")
    llm = FreshAnswers(args.out / "answers-cache.sqlite")
    condition = CONDITIONS[config["condition"]](
        llm, config["model"], config["store_budget"], args.note_effort or config["effort"]
    )
    answers = run(
        llm,
        instances,
        condition,
        model=config["model"],
        history_budget=config["history_budget"],
        workers=args.workers,
        effort=config["effort"],
        max_tokens=config["max_tokens"],
        out=args.out / "answers.jsonl",
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{len(answers)} answers, {sum(a.from_cache for a in answers)} from cache")


if __name__ == "__main__":
    main()
