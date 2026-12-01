"""No-harness baselines at one reasoning effort, with the largest output limit Sail allows.

EFFORT=minimal|medium|max \
    uv run python scripts/sail_effort_runs.py lme <condition> <model> <workers> <name>
EFFORT=... uv run python scripts/sail_effort_runs.py pab <model> <workers> <name>

Condition: none, evidence or full. Runs the dev split only: the held-out 350 need the repo's own
``longmemeval.run --split test --final``.

Needs HARNESS_OPENAI_BASE_URL and HARNESS_OPENAI_API_KEY. Each effort has its own cache and cost
log (``runs/llm_cache_nolimit_<effort>.sqlite``, ``runs/cost-nolimit-<effort>.jsonl``). The output
limit is min(the model's published maximum, context window minus Sail's 0.5% reserve minus an
estimate of the input). Runs stop once the total in ``runs/cost-nolimit-*`` reaches STOP_USD.
"""

import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, ".")
from harness.llm import (
    OPENAI_COMPAT_KEY,
    OPENAI_COMPAT_URL,
    CostLog,
    OpenAICompatLLM,
    ResponseCache,
    env_value,
)

CTX = 1_048_576
MODEL_MAX = {"moonshotai/Kimi-K3.1-Pro": 1_048_576, "deepseek-ai/DeepSeek-V4.1-Flash-1017": 384_000}
EFFORT = os.environ.get("EFFORT", "")
assert EFFORT in ("minimal", "medium", "max"), "set EFFORT"
STOP_USD = float(os.environ.get("STOP_USD", "130"))
LOG = Path("runs/nolimit-calls.jsonl")
_lock = threading.Lock()
_n = 0
_spent = 0.0


def spent():
    t = 0.0
    for f in glob.glob("runs/cost-nolimit-*.jsonl"):
        for line in Path(f).read_text().splitlines():
            if line.strip():
                t += json.loads(line)["usd"]
    return t


class SpendStop(RuntimeError):
    pass


def check_spend():
    """Stop all new calls once this rerun's total spend (every level and model) reaches STOP_USD."""
    global _n, _spent
    with _lock:
        if _n % 10 == 0:
            _spent = spent()
        _n += 1
        over = _spent >= STOP_USD
    if over:
        raise SpendStop(f"rerun spend ${_spent:.2f} reached the stop of ${STOP_USD}")


def output_limit(params):
    chars = sum(len(m["content"]) for m in params["messages"])
    return min(MODEL_MAX[params["model"]], int(CTX * 0.995) - (chars // 3 + 2000))


class MaxClient:
    """Stands in for openai.OpenAI: overrides the output limit and effort, streams, reassembles."""

    def __init__(self, create):
        self._create = create
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **params):
        check_spend()
        params.pop("max_tokens", None)
        params.update(
            max_tokens=output_limit(params),
            reasoning_effort=EFFORT,
            stream=True,
            stream_options={"include_usage": True},
        )
        t0 = time.time()
        text = []
        finish = None
        usage = None
        reasoning_chars = 0
        for ch in self._create(**params):
            if getattr(ch, "usage", None):
                usage = ch.usage
            if not ch.choices:
                continue
            c = ch.choices[0]
            if getattr(c.delta, "content", None):
                text.append(c.delta.content)
            for k in ("reasoning_content", "reasoning"):
                if isinstance(getattr(c.delta, k, None), str):
                    reasoning_chars += len(getattr(c.delta, k))
            finish = c.finish_reason or finish
        if finish is None or usage is None:
            raise RuntimeError("stream ended without a finish reason or usage")
        d = getattr(usage, "completion_tokens_details", None)
        with _lock, LOG.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "model": params["model"],
                        "effort": EFFORT,
                        "limit": params["max_tokens"],
                        "finish": finish,
                        "prompt": usage.prompt_tokens,
                        "completion": usage.completion_tokens,
                        "reasoning_tokens": getattr(d, "reasoning_tokens", None) if d else None,
                        "reasoning_chars": reasoning_chars,
                        "secs": round(time.time() - t0, 1),
                    }
                )
                + "\n"
            )
        return NS(
            choices=[NS(message=NS(content="".join(text)), finish_reason=finish)], usage=usage
        )


def make_llm(create=None, base_url=None):
    if create is None:
        import openai

        base_url, key = env_value(OPENAI_COMPAT_URL), env_value(OPENAI_COMPAT_KEY)
        create = openai.OpenAI(
            base_url=base_url, api_key=key, max_retries=2, timeout=7200
        ).chat.completions.create
    return OpenAICompatLLM(
        ResponseCache(Path(f"runs/llm_cache_nolimit_{EFFORT}.sqlite")),
        CostLog(Path(f"runs/cost-nolimit-{EFFORT}.jsonl")),
        MaxClient(create),
        base_url=base_url,
    )


def lme(cond, model, workers, name, llm):
    from longmemeval.conditions import CONDITIONS
    from longmemeval.loader import fingerprint, load, path_of, split
    from longmemeval.run import run, write_answers

    inst = split(load(path_of("s")), "dev")
    budget = 1_046_576
    ans = run(
        llm,
        inst,
        CONDITIONS[cond](llm, model, 4000),
        model=model,
        history_budget=budget,
        workers=workers,
    )
    out = Path("runs") / name / "answers.jsonl"
    write_answers(ans, out)
    (out.parent / "config.json").write_text(
        json.dumps(
            {
                "benchmark": "longmemeval",
                "condition": cond,
                "variant": "s",
                "model": model,
                "split": "dev",
                "n": len(inst),
                "questions_fingerprint": fingerprint(inst),
                "history_budget": budget,
                "reasoning_effort": EFFORT,
                "output_limit": "maximum allowed per request",
            },
            indent=2,
        )
    )
    cut = sum(a.stop_reason != "end_turn" for a in ans)
    print(
        f"{len(ans)} answers -> {out}  set {fingerprint(inst)}  not finished normally: {cut}",
        flush=True,
    )


def pab(model, workers, name, llm):
    from evaluation.report import format_report, read_history, read_strata, summarize
    from harness.llm import Completion, Usage
    from harness.runner import RunConfig, run_condition, write_records
    from memory.registry import CONDITIONS
    from pab.label_intents import read_labels
    from pab.loader import load_all
    from pab.samples import fingerprint, read_jsonl

    samples = read_jsonl(Path("data/samples/eval_subset.jsonl"))
    assert fingerprint(samples) == "2082d12d8b8f"
    users = {s.user_id for s in samples}
    logs = {u: log for u, log in load_all(Path("data/raw")).items() if u in users}
    calls = []

    class Collect:
        def complete(self, **kw):
            calls.append(kw)
            return Completion(text="{}", model=kw["model"], usage=Usage(), from_cache=True)

    cfg = RunConfig(decision_model=model, prompt_variant="evidence")
    run_condition(logs, samples, lambda u: CONDITIONS["none"](u, Collect()), Collect(), cfg, 4)
    assert len(calls) == len(samples)
    with ThreadPoolExecutor(workers) as p:
        list(p.map(lambda kw: llm.complete(**kw), calls))
    rec = run_condition(logs, samples, lambda u: CONDITIONS["none"](u, llm), llm, cfg, 4)
    out = Path("runs") / name / "decisions.jsonl"
    write_records(rec, out)
    (out.parent / "config.json").write_text(
        json.dumps(
            {
                "condition": "none",
                "n": 0,
                "samples_fingerprint": fingerprint(samples),
                "reasoning_effort": EFFORT,
                "output_limit": "maximum allowed per request",
                **cfg.model_dump(mode="json"),
            },
            indent=2,
            default=str,
        )
    )
    S = Path("data/samples/eval_subset.jsonl")
    print(
        format_report(
            summarize(
                rec,
                read_labels(Path("data/samples/intent_labels.jsonl")),
                read_strata(S),
                read_history(S, Path("data/raw"), cfg.sleep_gap),
            )
        )
    )
    print(f"records -> {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "lme":
        lme(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], make_llm())
    else:
        pab(sys.argv[2], int(sys.argv[3]), sys.argv[4], make_llm())
