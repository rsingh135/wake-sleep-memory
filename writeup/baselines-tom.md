# Write-up drafts: Kimi and DeepSeek baselines, RAG and KG baselines, cost inputs (tom05919)

<!-- Draft for #13, items 2 to 4 of Tom's outline; related work (item 1) is not in this file.
Sources: docs/results.md on main, entries 2026-11-30 (#38), 2026-11-30 (#37), 2026-11-28,
2026-11-27, 2026-11-20; PR #43; PR #25 and docs/results.md on origin/baseline/rag (2026-12-01, #9);
PR #28 and docs/results.md on origin/baseline/kg (2026-12-01, #10); issues #9, #10, #13, #38.
PRs #25 and #28 are open, so their entries are not on main yet. -->

## No-harness baselines: Kimi and DeepSeek

### Setup

- **Models:** `moonshotai/Kimi-K3.1-Pro` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` (context
  1,048,576 each) on Sail Research's OpenAI-compatible endpoint, default tier. List prices per
  million input / output tokens: $1.50 / $10.00 and $0.09 / $0.30.
- **Effort `minimal`, `medium` and `max`**, sent explicitly; temperature 0. DeepSeek at `minimal`
  produces no reasoning tokens; Kimi reasons for a median 106 tokens at `minimal` and 107 at
  `medium`.
- **No output limit:** each request asked for the most Sail allows. All 14,664 calls ended
  normally.
- **Prompts:** the repo's answer, decision (`evidence`) and judge prompts, unchanged, not the
  benchmarks' own; the scores compare with our other runs, not with published numbers.
- **Data:** LongMemEval dev split (150 questions, set `160d15d13ba2`), history budget 1,046,576, so
  `full` holds every session. ProAgentBench `none` on the main set (`2082d12d8b8f`, 1,994
  decisions). Intent is not scored.
- **Judge:** `claude-opus-5-5` at medium effort as Claude Code subagents, through
  `longmemeval.judge_external` unmodified. 300 verdicts graded twice all agreed. A first pass with
  a trimmed prompt was replaced; the unmodified prompt changed 3 of 2,700 verdicts.

### LongMemEval, dev split (150 questions)

| Model | Effort | `none` | `full` | `evidence` (ceiling) | `full` minus ceiling |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | minimal | 0.080 [0.040, 0.127] | 0.760 [0.687, 0.827] | 0.873 [0.813, 0.920] | -0.113 |
| DeepSeek-V4.1-Flash | medium | 0.080 [0.040, 0.127] | 0.913 [0.867, 0.953] | 0.907 [0.853, 0.947] | +0.006 |
| DeepSeek-V4.1-Flash | max | 0.080 [0.040, 0.127] | 0.913 [0.860, 0.953] | 0.913 [0.867, 0.953] | 0.000 |
| Kimi-K3.1-Pro | minimal | 0.080 [0.040, 0.127] | 0.933 [0.893, 0.967] | 0.947 [0.907, 0.980] | -0.014 |
| Kimi-K3.1-Pro | medium | 0.080 [0.040, 0.127] | 0.913 [0.867, 0.953] | 0.947 [0.907, 0.980] | -0.034 |
| Kimi-K3.1-Pro | max | 0.080 [0.040, 0.127] | 0.953 [0.920, 0.987] | 0.967 [0.933, 0.993] | -0.014 |

<!-- Source: docs/results.md on main, 2026-11-30 (#38); PR #43. Accuracy, 95% bootstrap intervals.
The last column is computed here from the two before it, as #37's table does. -->

### ProAgentBench, `none` (1,994 decisions)

| Model | Effort | Accuracy | F1 | AUROC | False alarm |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | minimal | 0.576 | 0.560 | 0.619 | 0.386 |
| DeepSeek-V4.1-Flash | medium | 0.571 | 0.541 | 0.603 | 0.365 |
| DeepSeek-V4.1-Flash | max | 0.583 | 0.572 | 0.609 | 0.391 |
| Kimi-K3.1-Pro | minimal | 0.603 | 0.614 | 0.628 | 0.427 |
| Kimi-K3.1-Pro | medium | 0.603 | 0.613 | 0.628 | 0.423 |
| Kimi-K3.1-Pro | max | 0.604 | 0.614 | 0.631 | 0.423 |

<!-- Source: docs/results.md on main, 2026-11-30 (#38); PR #43. -->

### What they show

- **`none` is a floor:** every run answered 0 of 138 answerable questions and abstained correctly
  on all 12 others.
- **DeepSeek needs reasoning to read the whole history:** `full` rises from 0.760 at `minimal` to
  0.913 at `medium` (25 questions gained, 2 lost; p < 0.001), and `medium` and `max` do not differ.
- **Kimi is near its ceiling at every effort.** `max` beats `medium` on `full` by 6 questions
  (none lost, p = 0.03).
- **Kimi leads DeepSeek** on `evidence` at `minimal` and `max` and on `full` at `minimal`; other
  gaps are within noise (12 unadjusted paired tests, intervals ±4 to ±7 points).
- **On ProAgentBench effort does not change either model's accuracy** (paired p ≥ 0.16). Kimi is
  2 to 3 points more accurate than DeepSeek at every effort, with more false alarms.

### How much room they leave for a harness

- **LongMemEval:** a harness has to beat `full` with the same model at the same effort, under the
  `evidence` ceiling. Kimi leaves 1.4 to 3.4 points, inside the noise. DeepSeek leaves 11.3 points
  at `minimal` (it loses the most questions on temporal-reasoning, 0.575 with 17 wrong, and multi-session, 0.700 with 12 wrong)
  and none at `medium` or `max`. Only DeepSeek at `minimal` has room larger than the interval
  width. TODO(tom): DeepSeek's `evidence` scores by type are not reported, so where the gap sits is
  not given.
- **Where a harness could still help is prompt size:** `full` sends 15.5M (Kimi) and 15.7M
  (DeepSeek) input tokens per run. TODO(tom): no per-run cost is given, so the saving is not given.
- **ProAgentBench:** no ceiling was run, so the room cannot be read off. DeepSeek `none` at
  `minimal` has fresh AUROC 0.523 (#9's entry), close to chance where the window is empty. The only
  DeepSeek memory rows (RAG and KG, below) do not raise overall AUROC. TODO(tom): Kimi's fresh
  numbers are not reported.

### Comparability with the GLM and Qwen baselines (#37)

| Model (entry) | `none` | `full` | `evidence` | `full` minus ceiling |
|---|---|---|---|---|
| GLM-5.3 (#37) | 0.093 | 0.867 | 0.920 | -0.053 |
| Qwen3.6-35B-A3B (#37) | 0.080 | 0.720 | 0.827 | -0.107 |
| DeepSeek-V4.1-Flash (#38) | 0.080 | 0.760 | 0.873 | -0.113 |
| Kimi-K3.1-Pro (#38) | 0.080 | 0.933 | 0.947 | -0.014 |

<!-- Source: docs/results.md on main, 2026-11-30 (#37) dev table and 2026-11-30 (#38). All at
effort `minimal`, dev 150. -->

- Same questions, answer prompt, judge, judge prompt and verdict rule. #37 ran at `minimal` with a
  1,024-token cap; no `minimal` answer here passed 1,024 tokens, so the cap makes no difference.
- **`minimal` is not the same reasoning everywhere:** GLM's cannot be turned off, DeepSeek has none,
  Kimi a median 106 tokens. Tiers also differ (GLM `balanced`, Qwen `flex`, these two default).
- #37 also has `medium` and `max` rows (flex tier, 131,072-token cap); #38 recommends comparing at
  `minimal` only. TODO(tom): whether to set those rows side by side.

## RAG and knowledge-graph baselines on ProAgentBench

### What each does

- **RAG (`--condition rag`, #9, PR #25)** stores each observed event as its rendered line. At a
  decision it recalls the 5 past lines, outside the 5-minute window, most similar to the recent
  activity (`paraphrase-multilingual-MiniLM-L12-v2`) that fit the recall budget, in time order.
  Query lines are embedded one by one and averaged, since the encoder reads only 128 tokens. Sleep
  drops the oldest lines until the store fits, with no model call.
- **Knowledge-graph priors (`--condition kg`, #10, PR #28)** count, with no model call, how often
  each application, window-title keyword and 3-hour time bucket was followed by chatbot use within
  5 minutes. Rates are smoothed toward the user's own rate; recall lists up to 8 present keys that
  depart most from it, with intent terms taken only from typed queries and chat titles visible at
  the time (never eval labels). Sleep evicts the least-observed keys until the store fits.

### How each differs from the paper's version

- **Numbers are not comparable:** the paper reports 55.0% accuracy for RAG and 60.1% for KG, its
  best memory baseline, but its labeled samples are not released, so `pab.samples` builds ours,
  and the prompts are ours.
- **KG** is re-implemented from the paper's description only; its code is not released.
  TODO(tom): which choices (key types, horizon, smoothing, eviction) the paper specifies.
- **RAG:** #9 asked for no sleep. Ours drops the oldest lines because the README applies the store
  budget to every condition, and rsingh135 agreed on #9. TODO(tom): the paper's retriever, k, query
  and decision model.

### Store 400 / recall 150, Haiku 5.5 at effort `low`

| Condition | Acc | False alarm | AUROC | Fresh acc | Fresh AUROC | Sleeps over budget | Memories cut | Peak store |
|---|---|---|---|---|---|---|---|---|
| `none` (2026-11-28) | 0.602 | 0.375 | 0.618 | 0.614 | 0.481 | n/a | n/a | n/a |
| `none` (rerun, paired) | 0.600 | 0.379 | 0.629 | 0.618 | 0.505 | n/a | n/a | n/a |
| `rag` | 0.591 | 0.433 | 0.624 | 0.584 | 0.492 | 94 of 96 | 21,880 | 47,358 |
| `kg` | 0.593 | 0.601 | 0.644 | 0.572 | 0.617 | 94 of 96 | 15,153 | 18,874 |

| Comparison | AUROC, all | AUROC, fresh | Accuracy, fresh | False alarm, all |
|---|---|---|---|---|
| `rag` minus `none` | -0.005 [-0.017, +0.007] | -0.012 [-0.037, +0.012] | **-0.034 [-0.059, -0.011]** | **+0.054 [+0.032, +0.078]** |
| `kg` minus `none` | +0.015 [-0.007, +0.041] | **+0.113 [+0.064, +0.165]** | **-0.046 [-0.089, -0.003]** | **+0.222 [+0.190, +0.255]** |
| `kg` minus `rag` | +0.020 [-0.002, +0.045] | **+0.125 [+0.073, +0.176]** | -0.012 [-0.057, +0.033] | **+0.168 [+0.136, +0.204]** |

<!-- Source: origin/baseline/rag docs/results.md, 2026-12-01 (#9); origin/baseline/kg
docs/results.md, 2026-12-01 (#10); PRs #25 and #28. Main set `2082d12d8b8f`, prompt `evidence`,
one run per condition. Paired 95% bootstrap CIs against the rerun `none`; bold = CI excludes zero;
exploratory, not corrected. -->

### Store 8,000 / recall 2,000, DeepSeek-V4.1-Flash at effort `minimal`

| Condition | Acc | False alarm | AUROC | Fresh acc | Fresh AUROC | Sleeps over budget | Memories cut | Peak store |
|---|---|---|---|---|---|---|---|---|
| `none` (#38, `minimal`) | 0.576 | 0.386 | 0.619 | 0.595 | 0.523 | n/a | n/a | n/a |
| `rag` | 0.577 | 0.430 | 0.620 | 0.580 | 0.509 | 76 of 96 | 20,477 | 54,939 |
| `kg` | 0.555 | 0.793 | 0.631 | 0.484 | 0.603 | 56 of 96 | 8,719 | 23,057 |

| Comparison | AUROC, all | AUROC, fresh | Accuracy, fresh | False alarm, all |
|---|---|---|---|---|
| `rag` minus `none` | +0.001 [-0.013, +0.016] | -0.014 [-0.040, +0.015] | -0.015 [-0.042, +0.014] | **+0.044 [+0.020, +0.071]** |
| `kg` minus `none` | +0.013 [-0.014, +0.038] | **+0.080 [+0.030, +0.133]** | **-0.111 [-0.162, -0.055]** | **+0.407 [+0.370, +0.443]** |
| `kg` minus `rag` | +0.011 [-0.014, +0.038] | **+0.094 [+0.041, +0.146]** | **-0.095 [-0.149, -0.045]** | **+0.363 [+0.328, +0.399]** |

<!-- Source: origin/baseline/rag docs/results.md, 2026-12-01 (#9); origin/baseline/kg
docs/results.md, 2026-12-01 (#10); PRs #25 and #28. `none` is #38's run, not rerun. Same CI
conventions as above. -->

### Caveats the sources state

- **At 400 tokens RAG can only search recent events:** a median 96% of its store at a decision was
  from the same day, so the row is close to a recency baseline. `recency` was not run at this
  budget. 72 of 5,864 chat events are longer than 150 tokens and can never be recalled.
- **RAG improves ranking nowhere** and says yes more often (+0.045 at both settings).
- **KG's fresh-AUROC gain comes mostly from p001 and p013.** Without them it is +0.054
  [-0.009, +0.123] at 400 and +0.012 [-0.051, +0.083] at 8,000, so under the 2026-11-27 plan
  neither is a result.
- **KG raises false alarms:** it says yes to 0.694 of decisions against 0.479 at 400, and 0.849
  against 0.462 at 8,000. Its leakage check was run at 400 only.
- **The 8,000 / 2,000 rows use a different decision model:** they compare only with DeepSeek
  `none`, never with a Haiku row (`selfedit`, `evict-*`, or the 400 / 150 rows).
- **Noise:** the two Haiku `none` runs differ by 0.011 AUROC and 0.024 fresh AUROC; there is no
  second DeepSeek `none`.

### Does RAG search the whole history at 8,000 / 2,000?

No. rsingh135 called this "the setting where RAG can search the whole history" (#9), and the
2026-11-27 plan calls it "the never-binding reference". That held for the self-editing stores of
the November pilots (0 of 94 sleeps over budget), not for RAG, which keeps raw event lines: its
store was over budget at 76 of 96 sleeps and 20,477 lines were cut. At a decision it held a median
14,100 tokens, against 27,000 to 220,000 in each user's whole log; only a 250,000-token store would
cut nothing. KG also binds (56 of 96 sleeps). So 8,000 / 2,000 is a longer window, not the whole
history. TODO(tom): run RAG at 250,000, or drop the claim.

## Inputs to the limitations and cost table

| Run | Model | Setting | Calls | Tokens | Cost, list price |
|---|---|---|---|---|---|
| LongMemEval `full`, dev 150, per effort | Kimi-K3.1-Pro | `minimal` / `medium` / `max`, no output limit | 150 per effort | input 15.5M per effort; output 24k / 24k / 72k | not given per run |
| LongMemEval `full`, dev 150, per effort | DeepSeek-V4.1-Flash | as above | 150 per effort | input 15.7M per effort; output 8k / 35k / 46k | not given per run |
| LongMemEval `none` and `evidence`, dev 150 | both | as above | 150 per run | not given | not given |
| ProAgentBench `none`, per effort | both | as above, prompt `evidence` | 1,994 per run | not given | not given |
| All #38 answers and decisions | both | as above | 14,664 (2,700 answers, 11,964 decisions) | not given | $121.00 (Kimi about $115.0, DeepSeek about $6.0) |
| #38 LongMemEval judging | `claude-opus-5-5`, medium, Claude Code subagents | 50 prompts per subagent, two passes | 2,700 verdicts per pass; 300 graded twice | not given | not given (no Sail credit) |
| Earlier Kimi and DeepSeek runs left out of #38 | both | 1,024 cap and default efforts; re-asks; ProAgentBench `recency`; held-out 350; Kimi ProAgentBench `max` at a 4,096 cap | not given | not given | not given |
| `none`, rerun for pairing | Haiku 5.5, effort `low` | ProAgentBench, prompt `evidence` | 1,994 decisions | not given | $0.57 |
| `rag`, 400 / 150 | Haiku 5.5, effort `low`; local MiniLM embeddings | as above | 1,994 decisions; no memory-side model calls | memory mean 136 per decision | $0.63 |
| `kg`, 400 / 150 | Haiku 5.5, effort `low` | as above | 1,994 decisions; no memory-side model calls | memory mean 128 per decision | $0.64 |
| `rag`, 8,000 / 2,000 | DeepSeek-V4.1-Flash, `minimal` | as #38 | 1,994 calls | memory mean 173 per decision | $0.32 |
| `kg`, 8,000 / 2,000 | DeepSeek-V4.1-Flash, `minimal` | as #38 | 1,994 calls | memory mean 232 per decision | $0.33 |
| `none` for 8,000 / 2,000 | DeepSeek-V4.1-Flash, `minimal` | #38's run, reused | none new | n/a | none new |

<!-- Source: docs/results.md on main, 2026-11-30 (#38); PR #43 and its review; origin/baseline/rag
2026-12-01 entries (#9) and PR #25; origin/baseline/kg 2026-12-01 entries (#10) and PR #28; issue
#9 comment of 2026-12-01 ("no model calls of their own"). Before any run, the 2026-11-20 entry on
main estimated about $0.60 each for `rag` and `kg` and about $0.50 for `none`.
origin/harness/recall-loop has no cost line for these runs. -->

- **Sail costs are upper bounds:** the harness's estimate ignores Sail's cached-token discount and
  holds one price per model; Sail's bill is the source of truth for the $121.00. TODO(tom): Haiku token
  counts, judge usage, and the cost of the runs left out of #38.

Limitations specific to these baselines:

- One run per condition; DeepSeek `none` has no rerun, so its noise is unknown.
- LongMemEval dev is 150 questions (±4 to ±7 points); paired tests are unadjusted.
- Prompts and judge are ours, so nothing compares with published results.
- Effort differs from the harness runs: `harness.run` sends `low`, and the same label means
  different amounts of reasoning per model.
- Intent is unscored in every run here.
- RAG at 400 / 150 is close to same-day recency, and 8,000 / 2,000 is not the whole history.
- KG's only gain rests on two users and comes with more false alarms; its intent terms have not
  been checked by hand.
- Budgets use `approx_tokens`, which undercounts Chinese text, so they are looser in real tokens.
- The 8,000 / 2,000 runs used `scripts/sail_effort_runs.py`'s client and a run script outside the
  repo; #43's review calls that script a record, not the supported path.
- All 7 ProAgentBench main users were used in earlier analyses; the held-out LongMemEval 350 have
  had four baseline passes across the team, none by a harness method.
- PRs #25 and #28 are open, so the RAG and KG code and entries are not on main.
