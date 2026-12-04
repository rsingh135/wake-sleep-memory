# wake-sleep-memory

Research harness for COS 597 Project 2: **does ranking memories by importance — for both
retrieval and forgetting — help an always-on agent decide when and how to help?**

Every condition is a *wake/sleep* agent:

- **Wake** — replay a user's screen-activity events in order; at each decision point the agent
  sees the last 5 minutes plus whatever its memory module recalls, and predicts
  `need_help` (yes/no) and the user's intent.
- **Sleep** — between days, the memory module consolidates under a fixed token budget.

Only the memory module differs between conditions:

| Condition | Memory |
|-----------|--------|
| A0 | none (zero-shot) |
| A | Claude-native file memory (memory tool, `MEMORY.md` index) |
| B | self-editing memory (add / update / delete + sleep rewrite) |
| C | B + importance ranking (LLM, behavioral, urgency) for retrieval and forgetting |
| evict-* | B's wake on a fixed-capacity store, no sleep rewrite: only the eviction policy forgets (oldest, LRU, LFU, scored = importance x recall frequency x recency) |
| R-* | recency, RAG, KG priors, Generative-Agents scoring, keep-everything |

## Data

Evaluated on [ProAgentBench](https://arxiv.org/abs/2602.04482) (17 users, ~28.5k events).
The dataset is research-only; it is downloaded locally into `data/` and never committed.
Do not download or use `volunteer_id_map.*`.

```bash
uv run python -m pab.download   # JSON event logs only, no screenshots
uv run python -m pab.samples    # decision samples -> data/samples/
```

The paper's labeled samples are not released, so `pab.samples` builds them: positives are
LLM-session onsets, negatives are matched non-LLM moments (same user, split, and preceding
app). The agent only ever sees events that started before the decision time. Each user's
first 40% of active days are warm-up (memory only); the rest are scored.

The raw data has no intent labels, so positives' real queries are mapped once to the
benchmark's 14 intent categories, and every condition is scored against that file:

```bash
uv run python -m pab.label_intents   # needs Anthropic credentials
```

## Running a condition

```bash
uv run python -m harness.run --condition none --n 200 --name a0-pilot
```

Always-on scoring: a decision at every moment of the scored days (the real mix, about 18%
help-seeking onsets on the main set) instead of the balanced sample, then how well the agent
does when it may only interrupt so many times a day:

```bash
uv run python -m pab.always_on                       # -> data/samples/always_on.jsonl
uv run python -m harness.run --condition evict-scored --name scored-always-on \
    --samples data/samples/always_on.jsonl --store-budget 400 --recall-budget 150
uv run python -m evaluation.always_on runs/scored-always-on
```

Sleep as a background job that shares the store with wake (the store keeps a version per note;
`overwrite`, `validate` and `invalidate` are the ways its result is committed, see `memory/cache.py`):

```bash
uv run python -m harness.run --condition evict-lru-concurrent-validate \
    --sleep-interval 60 --store-budget 400 --recall-budget 150
```

Credentials: put `HARNESS_ANTHROPIC_API_KEY=...` in a `.env` file in the repo root
(gitignored), or export that variable. It is read by the harness only, so tools that pick up
`ANTHROPIC_API_KEY` from your shell are unaffected. `ANTHROPIC_API_KEY` and `ant auth login`
still work when the harness variable is absent.

`--model` picks the model that decides; each decision record names it, and the report's cost
line prices it. Note-taking conditions also write their notes with it, so the model under test
gets no stronger note writer. `--effort` sets the decision's reasoning effort (default `low`),
and the notes are written at the same effort. Sleep rewrites and importance scoring
(`selfedit`, `importance*`, `evict-scored*`) stay with the sleep model. `config.json` records
the note-writing model and effort, and the service tier.

The decision prompt defaults to `evidence` (chosen in `docs/results.md`, 2026-11-16);
`--prompt-variant v1` reproduces the earlier pilots. Responses are cached in `runs/llm_cache.sqlite` (reruns are free) and every billed call is
logged to `runs/cost.jsonl`. Timing metrics follow the benchmark (accuracy, precision,
recall, F1, plus false-alarm rate); intent is scored on true positives only.

Re-score a saved run without API calls: `uv run python -m evaluation.report runs/a0-pilot`.
Compare two runs on their shared decisions, with paired bootstrap intervals and McNemar:
`uv run python -m evaluation.compare runs/a0-pilot runs/recency-pilot`.
Both also report **fresh** decisions (no chatbot use in the agent's 5-minute window) separately
from in-window ones: most positives are the user returning to a chat they can be seen using,
and fresh decisions are where memory has to help.
The report also splits results by active days of history before each decision (<3, 3–7, 7–14,
14+), for users with ≥7 active days (the main analysis) and for all users in the samples file;
this reads the event logs in `data/raw` (`--data-dir`) for prior sleeps and users' total days.
Pilot numbers so far are in [`docs/results.md`](docs/results.md).

## LongMemEval

A second benchmark: 500 questions about long multi-session chat histories
([Wu et al., 2024](https://github.com/xiaowu0162/LongMemEval)). The dataset is downloaded
from Hugging Face into `data/longmemeval/` and is never committed; its licence is not stated
in the benchmark's README, so treat it like the rest of `data/`.

```bash
uv run python -m longmemeval.loader --variant oracle   # 15 MB: evidence sessions only
uv run python -m longmemeval.loader --variant s        # 277 MB: about 48 sessions per question
uv run python -m longmemeval.run --condition full --variant s --history-budget 100000
uv run python -m longmemeval.judge runs/lme-full --variant s
```

| Condition | What the answering model sees |
|---|---|
| `none` | the question only |
| `full` | every session, the oldest dropped until the rest fit `--history-budget` |
| `evidence` | only the sessions marked as evidence: perfect retrieval, the ceiling |
| `memory-lru`, `memory-oldest` | notes our memory harness wrote while reading the sessions, recalled for the question |
| `memory-lru-archive`, `memory-oldest-archive` | the same, but evicted notes go to an archive recall can still reach, and recall quotes the raw conversation behind the notes it shows |
| `memory-lru-archive-dense` | the same, with recall ranked by sentence embeddings instead of character overlap (needs `uv sync --extra embed`) |
| `memory-lru-archive-dense-record` | the same, but quotes may come from anywhere in the raw record, and notes get a quarter of the recall budget instead of half |
| `memory-lru-archive-dense-record-widen`, `…-dated`, `…-widen-dated` | two recall switches that did not help: the three best notes widen the search of the record, and notes are shown oldest first with their dates |
| `memory-lru-archive-dense-record-resolve` | notes also write the date a relative mention ("three weeks ago") works out to; did not help |
| `memory-lru-archive-dense-record-again` | recall as a loop: the model sees what the question found and may ask for two more searches; did not help at `minimal` |
| `memory-lru-archive-dense-record-again-keyword` | the same, with those further searches ranked by keyword match (BM25) instead of embeddings; found more evidence, did not raise accuracy at `minimal` |
| `memory-lru-dense`, `memory-oldest-dense` | the forgetting study: embedding recall with no archive, so an evicted note is gone |
| `memory-lru-dense-oracle` | the same, but eviction never takes a note written from an evidence turn: the best any eviction policy could do |
| `retrieval-lexical`, `retrieval-dense` | plain retrieval at the same budget: the most relevant passages of the whole history, no notes, no model calls |

- `--model` picks the answering model.
- **Held-out questions.** Runs use the `dev` split by default: 150 questions, every type in
  proportion (question set `160d15d13ba2`). The other 350 (`--split test`, set
  `4bdebd0c6aa9`) are for final runs only and need `--final`. Develop and tune on `dev`;
  run `test` once per method, after the method is fixed. `--n` takes fewer questions from
  the chosen split, for smoke tests.
- Histories in `s` are 115k to 130k tokens by the harness ruler (`approx_tokens`), so `full`
  at the default budget already drops old sessions; set the budget to what the model under
  test can hold.
- `longmemeval.judge` grades each answer with one LLM call and prints accuracy overall, per
  question type, and on answerable and abstention questions, with bootstrap intervals. Its
  prompts and judge model are ours, not the paper's, so compare its numbers between our own
  runs only. `answers.jsonl` has the fields the benchmark's own scorer reads, for published
  protocol numbers.
- **Memory harness.** The `memory-*` conditions feed every session to the wake/sleep memory
  turn by turn, sleep after each conversation, and show the answering model only the notes
  recalled for the question. `--history-budget` is then the recall budget and
  `--store-budget` what the store is cut to at sleep. The model under test also writes the
  notes, at the run's `--effort`. Each question builds its own memory, so a run makes about one extra call per
  session (roughly 50 per question on `s`).

  ```bash
  uv run python -m longmemeval.run --condition memory-lru --variant s --model $M \
      --history-budget 2000 --store-budget 8000 --name lme-memory-lru-$M
  ```
- **Where a memory run loses the evidence.** Each answer of a `memory-*` run carries a
  trace of how far the dataset's evidence turns got: never noted, noted then dropped, kept
  but not recalled, or recalled. After judging, `longmemeval.losses` reports accuracy by
  stage and question type. The trace follows the batch a note was written from, so it is an
  upper bound: a note from the right batch need not hold the fact.

  ```bash
  uv run python -m longmemeval.losses runs/lme-memory-lru-$M
  ```
- Memory modules take any `memory.base.Observation` (a screen event, a chat turn) and recall
  for an explicit question when the decision context carries one.

### Open models

Any model whose name does not start with `claude` is sent to an OpenAI-compatible endpoint.
Put the endpoint and key in `.env` (gitignored), never in the shell history or a commit:

```
HARNESS_OPENAI_BASE_URL=https://.../v1
HARNESS_OPENAI_API_KEY=...
```

The no-harness baseline for one model, on the `dev` split (question set `160d15d13ba2`:
check the fingerprint the run prints):

```bash
M=<model name on the endpoint>
uv run python -m longmemeval.run --condition none     --variant s --model $M --name lme-none-$M
uv run python -m longmemeval.run --condition full     --variant s --model $M --name lme-full-$M \
    --history-budget <tokens the model can hold, minus about 2,000>
uv run python -m longmemeval.run --condition evidence --variant s --model $M --name lme-evidence-$M
uv run python -m longmemeval.judge runs/lme-full-$M --variant s --model <judge model>
```

Use the same judge model for every run that will be compared. `--history-budget` is in
harness-ruler tokens, which can undercount a model's own tokenizer: if the server rejects a
prompt as too long, lower it and note the value used. Responses are cached in
`runs/llm_cache.sqlite`, so a rerun after a failure only pays for what is missing.

- **Reasoning models.** `--effort` (for example `minimal`) is sent as the reasoning effort
  and recorded in `config.json`. Reasoning tokens count against the 1,024-token answer cap,
  so set it for any model that reasons by default. Use one effort for every run that will
  be compared.
- **Service tier.** `HARNESS_OPENAI_SERVICE_TIER` (in `.env` or the environment) picks the
  endpoint's queue, e.g. `balanced`. `flex` is served only as background responses, so the
  harness submits each request and polls it until done: give such runs more `--workers`.
  A few failed polls in a row (outage, rate limit, server error) are ridden out with backoff
  before the response is cancelled.
- **Long runs.** `longmemeval.run` appends each answer to `answers.partial.jsonl` as soon
  as it is ready, and writes `answers.jsonl` and `config.json` only once every question is
  answered, so a judge never grades an incomplete run. A question that raises does not stop
  the others: the run ends by naming the failed questions, and rerunning the same command
  answers them. Answers that finished normally come back from the response cache; cut-off
  ones are asked again.
- **Ctrl-C** stops questions not yet started, but the ones in flight run to the end first
  (on `flex`, possibly a long wait). Their answers still reach the response cache.
- **A judge outside the harness** (for example Claude Code subagents):
  `uv run python -m longmemeval.judge_external export RUN_DIR` writes the judge prompts in
  batches. The judge answers each prompt in a `batch-NNN.verdicts.jsonl`, and
  `... judge_external score RUN_DIR --judge "<name>"` scores those replies the way
  `longmemeval.judge` does.

## Your own screen, as a qualitative check

[screenpipe](https://github.com/screenpipe/screenpipe) records your screen locally into
`~/.screenpipe/db.sqlite`. `screenpipe.load` turns a stretch of that recording into the same
event stream the harness replays, so a memory condition can be read on real all-day data:

```bash
npx -y screenpipe@latest record --disable-audio    # record for a few days first
uv run python -m screenpipe.load --start 2026-11-28 --end 2026-12-03 --summarize
```

Consecutive frames of one app and window become one event; chatbot sessions are recognised
from the URL, app or tab title. `--summarize` sends up to 2,000 characters of on-screen text
per event to the Anthropic API to write its one-line summary; without it events carry only
app and window. The database is opened read-only and the output goes to `data/screenpipe/`
(gitignored). It is one person with inferred labels and no typed queries (screenpipe does not
keep them by default), so use it to read what each condition keeps and forgets, not to score.
Never commit the output or quote it.

Then replay it through a condition and read the store after each sleep, and what is recalled
at the start of each chatbot session (tight budgets, so forgetting has to choose):

```bash
uv run python -m harness.inspect_memory --condition selfedit \
    --log data/screenpipe/me.json --days 5 --store-budget 400 --recall-budget 150
```

## Adding a memory condition

1. Implement the `MemoryModule` protocol from `memory/base.py` (`observe`, `recall`,
   `consolidate`) in a new file under `memory/` (or `memory/baselines/` for a baseline).
   `recall` must stay within `budget_tokens` (use `approx_tokens`); `consolidate` must leave
   the store within its budget.
2. Make every LLM call through the `LLM` passed to your factory, never a raw client, so it is
   cached and cost-logged. Use `SLEEP_MODEL` for consolidation unless there is a reason not to.
3. Register a factory in `memory/registry.py`; it becomes `--condition <name>`.
4. Add tests with `tests/fakes.py` (`FakeLLM`) — no network in tests.
5. Run a pilot (`--n 200`) and add the aggregate numbers to `docs/results.md`.

## Rules for this repo

The repo will be public. Never commit dataset files, real queries, window titles or
screenshots, excerpts in test fixtures, API keys or `.env`, or code copied from the paper's
repository. Write aggregate numbers only.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
