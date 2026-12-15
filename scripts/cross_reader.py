"""Answer a LongMemEval run's questions with another model, from the memory the run's own
model wrote: the notes and the recall are the source run's, only the reader changes. Says
whether what a memory holds or who reads it limits the score.

    uv run --extra optical --extra embed python scripts/cross_reader.py \\
        runs/<run> runs/<out> --model <reader> --effort <effort>

The condition, split, budgets and note-writing model and effort are read from the source
run's config.json, so the notes come from the response cache.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from harness.llm import default_llm
from longmemeval.conditions import CONDITIONS
from longmemeval.loader import DATA_DIR, fingerprint, load, path_of, split
from longmemeval.run import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the run whose memory is read")
    parser.add_argument("out", type=Path, help="directory for the new run")
    parser.add_argument("--model", required=True, help="the model that answers")
    parser.add_argument("--effort", required=True, help="its reasoning effort")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    config = json.loads((args.source / "config.json").read_text())
    instances = split(load(path_of(config["variant"], DATA_DIR)), config["split"])
    if fingerprint(instances) != config["questions_fingerprint"]:
        raise SystemExit("the questions on disk are not the ones the run answered")
    llm = default_llm()
    note_effort = config.get("note_effort") or config["effort"]
    condition = CONDITIONS[config["condition"]](
        llm, config["model"], config["store_budget"], note_effort
    )
    answers = run(
        llm,
        instances,
        condition,
        model=args.model,
        history_budget=config["history_budget"],
        workers=args.workers,
        effort=args.effort,
        max_tokens=config["max_tokens"],
        out=args.out / "answers.jsonl",
    )
    config |= {
        "note_model": config["model"],
        "note_effort": note_effort,
        "model": args.model,
        "effort": args.effort,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{len(answers)} answers, {sum(a.from_cache for a in answers)} from cache")


if __name__ == "__main__":
    main()
