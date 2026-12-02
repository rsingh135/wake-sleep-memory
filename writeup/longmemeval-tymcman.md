<!--
Draft of TyMcMan's sections for the write-up (#13). Structure follows runs/logs/writeup-outline-tymcman.md.
Numbers come only from:
  [R37]  docs/results.md on main, entry "2026-11-30: LongMemEval no-harness baselines, GLM-5.3 and Qwen3.6-35B-A3B (#37)"
  [R38]  docs/results.md on main, entry "2026-11-30: No-harness baselines, Kimi-K3.1-Pro and DeepSeek-V4.1-Flash ... (#38)"
  [RSPL] docs/results.md on main, entry "2026-11-30: held-out questions, and the concurrent-sleep run as launched"
  [JDG]  longmemeval/judge.py on main (module docstring, SYSTEM, _RULES, parse_verdict, summarize, _score)
  [README] README.md on main, section "LongMemEval"
  [RL]   docs/results.md on origin/harness/recall-loop, entry "2026-12-02: memory harness on LongMemEval, Qwen3.6-35B-A3B at `minimal` (dev)"
  [G46]  runs/logs/harness46-glm-table.md
  [I46a] issue #46, TyMcMan comment "GLM-5.3 at `minimal`, dev 150: the harness gain carries over ..."
  [I46b] issue #46, TyMcMan comment "GLM rerun at the branch tip (`0ae7a3e`, with the note-writing fix)"
-->

# LongMemEval: setup, judge, baselines, effort, and harness results

## 1. LongMemEval setup

**Benchmark.** LongMemEval (Wu et al., 2024), variant `s`: 500 questions, each with its own
chat history of about 48 sessions, 115k to 130k tokens by our ruler. There are six question
types; 30 questions are abstention questions, whose answer is not in the history.

**Split, fixed before any run.** `dev` is 150 questions, every type in proportion (question
set `160d15d13ba2`). The other 350 are held out (set `4bdebd0c6aa9`). Each run prints its
set's fingerprint, and `longmemeval.run` refuses held-out questions without `--final`. All
development and tuning use `dev`.

| Question type | `dev` | held-out |
|---|---|---|
| single-session-user | 21 | 49 |
| single-session-assistant | 17 | 39 |
| single-session-preference | 9 | 21 |
| multi-session | 40 | 93 |
| temporal-reasoning | 40 | 93 |
| knowledge-update | 23 | 55 |
| answerable / abstention | 138 / 12 | 332 / 18 |

<!-- source: [RSPL] split and fingerprints; counts from the per-type tables in [R37]; history size and sessions per question from [README] -->

**Conditions.**
- `none`: the question only. The floor.
- `full`: every session. The history budget (1,046,000 ruler tokens for GLM, 260,000 for
  Qwen) is above the longest history (128,392 on `dev`, 130,163 on held-out), so every
  history fit whole. No prompt was rejected as too long.
- `evidence`: only the sessions marked as evidence. Perfect retrieval, the ceiling.
- `retrieval-*` and `memory-*`: see the method section. TODO(TyMcMan): cross-reference.

**Answering.** The repo's own answer prompt, not the paper's, at temperature 0. Reasoning
effort is set per run. Reasoning comes back in a separate field, so none of it appears in the
answers.

**Answer room and reasoning room.** The visible answer gets 1,024 tokens. Since #42, reasoning
room is added on top by effort. At `minimal` nothing is added, so the 1,024 tokens also cover
any reasoning. The `medium` and `max` baselines used 131,072 tokens in total. Main's default
totals (25,600 at `medium`, 66,560 at `max`) would have cut off only the 4 runaways in
Section 4.

**Models and endpoint.** Both run on Sail Research's OpenAI-compatible endpoint.
- `zai-org/GLM-5.3`: 1,048,576-token context. Its reasoning cannot be turned off. At `minimal`
  it ran on the `balanced` tier as chat completions.
- `Qwen/Qwen3.6-35B-A3B`: 262,144-token context, served only on the `flex` tier.
- `flex` takes only background requests, which the harness submits and polls. Both models ran
  on `flex` at `medium` and `max`, since long reasoning on a synchronous request could outlast
  the client's 10-minute read timeout.
- Kimi-K3.1-Pro and DeepSeek-V4.1-Flash are in their own section (Tom, #38).

**Token counts.** Budgets are set with the harness ruler (`approx_tokens`). Server-counted
`full` prompts have a median of 105k tokens for GLM and 109k for Qwen, so the ruler counts
about 18% more than GLM's tokenizer and 14% more than Qwen's.

## 2. Judge protocol, and how it differs from the benchmark's

**Same as the benchmark.** One yes/no call per answer, with a grading rule that depends on the
question type, and accuracy as the share of yes. Abstention questions also count inside their
question type.

**Different from the benchmark.**

| | Benchmark | Ours |
|---|---|---|
| Judge model | GPT-4o | `claude-opus-5-5` at medium effort, as Claude Code subagents (`longmemeval.judge_external`); 50 prompts per subagent, each graded on its own |
| Prompts | the paper's | the same rules, in our wording |
| Judge reply | 10 tokens | a sentence or two of reasoning, then a last line of yes or no |
| Verdict parsing | any reply that contains "yes" | the last line must be exactly yes or no; anything else is unusable, counted wrong and reported |

<!-- source: [JDG] module docstring, SYSTEM, parse_verdict, summarize; [R37] Setup, "Judge" bullet -->

- Strict parsing matters for a judge that reasons: under the contains-"yes" rule, "no, though
  yes in part" would pass.
- We report 95% bootstrap intervals over questions (2,000 resamples).

**What this means.** Our numbers compare with each other, not with published ones.
`answers.jsonl` has the fields the benchmark's own scorer reads, so published-protocol numbers
can still be made. TODO(TyMcMan): team question: also score once with the benchmark's GPT-4o
script? It needs an OpenAI key.

**Reliability.**
- **Blind audit.** A second grader re-graded 121 verdicts blind and agreed on 120. The sample
  was 30 yes and 30 no verdicts at random, every cut-off answer, and every abstention judged
  yes in `full`. The one error was too strict (one held-out Qwen `evidence` answer, 0.3
  points), and was left as judged.
- **Double grading.** In the Kimi and DeepSeek runs (#38, PR #43), with the same judge, 300 of
  2,700 verdicts were graded twice by independent subagents. All agreed.
- **Unusable replies.** None in the #37 baselines, at any effort.
- **Self-corrections.** The judge grades the answer a response settles on. Qwen often opens
  with a wrong value and corrects itself; these count as correct and are worth about 3–10
  points of Qwen's scores, depending on the run. GLM almost never does this. A grader that
  scored the first answer given would lower Qwen relative to GLM.

## 3. No-harness baselines: Qwen and GLM

Effort `minimal`, with 95% bootstrap intervals:

| Model | Split | `none` | `full` | `evidence` (ceiling) | `full` minus ceiling |
|---|---|---|---|---|---|
| GLM-5.3 | dev 150 | 0.093 [0.047, 0.140] | 0.867 [0.813, 0.920] | 0.920 [0.873, 0.960] | -0.053 |
| GLM-5.3 | held-out 350 | 0.069 [0.043, 0.094] | 0.891 [0.860, 0.926] | 0.949 [0.923, 0.971] | -0.057 |
| Qwen3.6-35B-A3B | dev 150 | 0.080 [0.040, 0.127] | 0.720 [0.647, 0.787] | 0.827 [0.767, 0.887] | -0.107 |
| Qwen3.6-35B-A3B | held-out 350 | 0.051 [0.029, 0.074] | 0.709 [0.660, 0.754] | 0.840 [0.800, 0.877] | -0.131 |

<!-- source: [R37] first table of "Dev split (150 questions, set `160d15d13ba2`)" and of "Held-out split (350 questions, set `4bdebd0c6aa9`): baselines only" -->

- **`none` works as a floor.** On `dev`, Qwen answered none of the 138 answerable questions
  and abstained correctly on all 12 others. GLM answered 2, both from general knowledge after
  saying it had no record, which the "contains the answer" rule accepts.
- **GLM reads a whole ~105k-token history almost as well as the evidence alone:** 5.3 points
  under the ceiling on `dev`, 5.7 on held-out. Its largest per-type gaps are 9 to 11 points
  (`dev`: preference, multi-session, knowledge-update; held-out: temporal-reasoning,
  preference, multi-session).
- **Qwen loses 11 points to the long context on `dev`,** mostly in multi-session (0.525
  against 0.700) and temporal-reasoning (0.600 against 0.775).
- **On held-out, Qwen's losses spread to more types:** preference -0.43 (0.381 against 0.810,
  n=21), knowledge-update -0.25 and single-session-user -0.12, besides multi-session -0.10 and
  temporal-reasoning -0.09.
- **Held-out agrees with `dev`.** Every held-out overall `full` and `evidence` score lies inside
  the `dev` run's 95% interval. Per type, two fall outside: Qwen `full` knowledge-update and
  Qwen `evidence` single-session-user.

**Held-out disclosure.** The 350 were run openly as no-harness baselines and stored apart
from the `dev` runs. Each was answered three times per condition and model, once at each
effort. The `minimal` settings were fixed after an 8-question smoke test, before any `dev`
result, and never changed. The `medium` and `max` runs used the `dev` runs' settings; the
decision to run them came after the `minimal` held-out results were known. Nothing was tuned
on the 350, and no harness method has seen them.

TODO(TyMcMan): [R37] also records that the owner asked on #37 for the 350 to be held back and
that they were run at the assignee's decision. Decide whether the paper says so, and (team
question) whether it reports held-out numbers at all.

**Cut-offs and refusals.** On `dev`, 1 of 900 answers was cut off at 1,024 tokens (Qwen,
`evidence`). On held-out, Qwen had 5 in `evidence` and 4 in `full`, and GLM 1 in `full`, which
spent all 1,024 tokens on reasoning. Cut-off answers are judged as returned: all 6 in
`evidence` were judged wrong, which lowers Qwen's ceiling slightly, and 3 of the 4 Qwen
cut-offs in `full` were judged correct. There were no refusals.

## 4. Effort study: `minimal`, `medium`, `max`

The same conditions on both splits, rerun at `medium` and `max`. Prompts, budgets, temperature
and judge are unchanged; tier and output room are as in Section 1.

**Dev 150:**

| Model | Effort | `full` | `evidence` | `full` minus ceiling |
|---|---|---|---|---|
| GLM-5.3 | minimal | 0.867 [0.813, 0.920] | 0.920 [0.873, 0.960] | -0.053 |
| GLM-5.3 | medium | 0.887 [0.833, 0.933] | 0.907 [0.853, 0.953] | -0.020 |
| GLM-5.3 | max | 0.920 [0.873, 0.960] | 0.920 [0.880, 0.960] | 0.000 |
| Qwen3.6-35B-A3B | minimal | 0.720 [0.647, 0.787] | 0.827 [0.767, 0.887] | -0.107 |
| Qwen3.6-35B-A3B | medium | 0.773 [0.700, 0.840] | 0.873 [0.813, 0.927] | -0.100 |
| Qwen3.6-35B-A3B | max | 0.813 [0.753, 0.873] | 0.873 [0.820, 0.927] | -0.060 |

<!-- source: [R37] "More reasoning: effort `medium` and `max`, dev split", first table -->

**Held-out 350:**

| Model | Effort | `full` | `evidence` | `full` minus ceiling |
|---|---|---|---|---|
| GLM-5.3 | minimal | 0.891 [0.860, 0.926] | 0.949 [0.923, 0.971] | -0.057 |
| GLM-5.3 | medium | 0.906 [0.874, 0.934] | 0.946 [0.920, 0.969] | -0.040 |
| GLM-5.3 | max | 0.940 [0.911, 0.963] | 0.954 [0.931, 0.974] | -0.014 |
| Qwen3.6-35B-A3B | minimal | 0.709 [0.660, 0.754] | 0.840 [0.800, 0.877] | -0.131 |
| Qwen3.6-35B-A3B | medium | 0.806 [0.763, 0.846] | 0.897 [0.866, 0.929] | -0.091 |
| Qwen3.6-35B-A3B | max | 0.797 [0.754, 0.837] | 0.889 [0.854, 0.920] | -0.091 |

<!-- source: [R37] "More reasoning: effort `medium` and `max`, held-out split", first table -->

- **At `max`, GLM's long-context gap is almost closed:** from -0.053 to 0.000 on `dev`, and
  from -0.057 to -0.014 on held-out.
- **Qwen's gap only shrinks,** from 11–13 points at `minimal` to 6–10 at `medium` and `max`.
  On `dev` the `full` gain is mostly multi-session (0.53 → 0.73) and temporal-reasoning
  (0.60 → 0.75).
- **For Qwen, `max` is no better than `medium`.** On held-out, `full` is 0.806 at `medium`
  and 0.797 at `max`. The 4-point `dev` gain from `medium` to `max` (0.773 to 0.813) did not
  replicate, so it was within noise. Only 20 of Qwen's 150 `dev` answers are identical between
  the two efforts, and with no same-effort rerun, sampling noise and effort cannot be told
  apart.
- **Effort lifts Qwen's ceiling by about 5 points** (`dev` 0.827 → 0.873; held-out 0.840 →
  0.897 and 0.889). GLM's ceiling stays at 0.907–0.920 on `dev` and 0.946–0.954 on held-out.
  `none` stays between 0.051 and 0.093.
- **With only the evidence sessions, Qwen's preference answers get worse as reasoning grows:**
  0.810 → 0.476 → 0.524 on held-out (n=21), 0.778 → 0.556 → 0.556 on `dev` (n=9). Its
  held-out `full` preference score is 0.381 at every effort.

**Consequence.** A harness's room depends on the effort it is compared at, so harness runs use
the baseline's effort, and notes are written at that effort too (#45).

**Reasoning length and cost.** Median output tokens on `dev` `full`, reasoning included: GLM
112 at `medium` and 318 at `max`; Qwen about 1,230–1,290 at both. At `minimal`, `dev` `full`
produced 15k (GLM) and 14k (Qwen) output tokens over 150 answers.

| Model | Efforts | Billed calls | Input tokens | Output tokens | Approx. cost (list price) |
|---|---|---|---|---|---|
| GLM-5.3 | `minimal` | 1,500 | 55.5M | 116k | $28 |
| GLM-5.3 | `medium` + `max` | 3,000 | 111.0M | 1.52M | $47 |
| Qwen3.6-35B-A3B | `minimal` | 1,500 | 57.5M | 119k | $3 |
| Qwen3.6-35B-A3B | `medium` + `max` | 3,000 | 115.1M | 3.31M | $7 |

<!-- source: [R37] held-out "Tokens and cost" bullet (minimal: smoke tests, dev and held-out) and the medium/max "Tokens and cost" table (dev and held-out with smoke tests, flex list price); medians and minimal output tokens from the dev sections -->

This feeds the joint cost table. TODO(TyMcMan): median output tokens at `minimal` are not in
the sources.

**Runaways.** Every cut-off at `medium` and `max` was a GLM `full` answer that reasoned
through the whole 131,072-token cap and returned nothing: 4 of the 6,000 answers at these
efforts (1 on `dev`, 3 on held-out). Re-asking the `dev` one with a 917,504-token cap gave an
answer in 1,169 tokens, so the cause was a loop, not the cap. Apart from it, the largest `dev`
answer was 35,692 tokens. Qwen had no cut-offs.

**Proposed joint figure (with Tom).** `full` minus ceiling against effort for all four models
on `dev` 150: GLM and Qwen from the table above, Kimi and DeepSeek from #38 (PR #43, Tom's
section). The caption should note that Kimi and DeepSeek had no output limit; #38 reports
that none of their `minimal` answers exceeded 1,024 tokens.

## 5. Harness results on LongMemEval (#46)

rsingh135 ran the Qwen conditions on branch `harness/recall-loop`; TyMcMan ran the GLM ones
for #46. All were judged with the Section 2 pipeline.

**Settings.** `dev` 150, effort `minimal`, answer room 1,024 tokens, Sail `flex`. Recall
budget 2,000 tokens and note store 2,000 tokens, so the answer sees under 2% of the history.
The model under test writes its own notes, at the same effort. GLM ran at commit `d13e908`,
then the best condition again at `0ae7a3e`, after the note-writing fix. (GLM's `minimal`
baselines ran on `balanced`, its harness runs on `flex`.)

**Conditions** (full definitions in the method section). `retrieval-dense` is plain search
over the whole history by sentence embeddings, with no notes. `memory-lru-archive` is the
harness before #46. `memory-lru-archive-dense-record` (best) ranks recall by embeddings and
quotes from anywhere in the raw record.

**Accuracy, `dev` 150, `minimal`,** with 95% bootstrap intervals:

| Condition | Qwen3.6-35B-A3B | GLM-5.3 |
|---|---|---|
| `none` | 0.080 [0.040, 0.127] | 0.093 [0.047, 0.140] |
| `retrieval-dense` | 0.680 [0.607, 0.753] | 0.780 [0.713, 0.847] |
| `memory-lru-archive` | 0.600 [0.527, 0.680] | 0.633 [0.560, 0.713] |
| `memory-lru-archive-dense-record` | **0.780 [0.713, 0.847]** | **0.813 [0.747, 0.873]** |
| `full` | 0.720 [0.647, 0.787] | 0.867 [0.813, 0.920] |
| `evidence` (ceiling) | 0.827 [0.767, 0.887] | 0.920 [0.873, 0.960] |

<!-- source: Qwen: [RL] "What each addition bought" table and Setup (#37 baselines); Qwen `none` from [R37] dev table. GLM: [G46], best = 0ae7a3e row; `none`/`full`/`evidence` are the [R37] dev baselines, repeated in [G46] -->

- GLM's best row is the `0ae7a3e` run. The `d13e908` run scored 0.827 [0.767, 0.887]; the two
  differ on 6 verdicts (2 gained, 4 lost, p = 0.688).
- Qwen's best scores 0.780 [0.713, 0.847] both before and after the note-writing fix (2
  gained, 2 lost). Its per-type numbers below are from before the fix. TODO(TyMcMan): per-type
  numbers for the Qwen run with the fix.

**By question type** (best = `memory-lru-archive-dense-record`, ret. = `retrieval-dense`):

| Question type (n) | Qwen ret. | Qwen best | Qwen `full` | Qwen `evidence` | GLM ret. | GLM best | GLM `full` | GLM `evidence` |
|---|---|---|---|---|---|---|---|---|
| single-session-user (21) | 1.000 | 1.000 | 0.952 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-session-assistant (17) | 0.882 | 0.941 | 1.000 | 1.000 | 0.941 | 0.941 | 1.000 | 1.000 |
| single-session-preference (9) | 0.778 | 0.778 | 0.667 | 0.778 | 0.778 | 1.000 | 0.778 | 0.889 |
| multi-session (40) | 0.475 | 0.700 | 0.525 | 0.700 | 0.625 | 0.750 | 0.775 | 0.875 |
| temporal-reasoning (40) | 0.450 | 0.600 | 0.600 | 0.775 | 0.675 | 0.650 | 0.875 | 0.900 |
| knowledge-update (23) † | 0.957 | 0.913 | 0.870 | 0.870 | 0.913 | 0.870 | 0.826 | 0.913 |
| answerable (138) | 0.667 | 0.761 | 0.710 | 0.819 | 0.775 | 0.812 | 0.862 | 0.928 |
| abstention (12) | 0.833 | 1.000 | 0.833 | 0.917 | 0.833 | 0.833 | 0.917 | 0.833 |

<!-- source: Qwen: [RL] per-type table (best = run before the note-writing fix). GLM: [G46] (best = 0ae7a3e row) -->

† Archived notes are frozen, so knowledge-update is where the harness could fall behind. No
loss is visible there at n=23. Abstention questions also count inside their question type.

**The test, fixed in the outline before the GLM runs:** each harness condition (here also
plain retrieval) minus `full` on the same 150 questions, with a paired bootstrap interval and
an exact McNemar p from `evaluation.metrics`, unadjusted, with the number of comparisons
stated. For GLM these are the first four rows below. The other seven were added after the
results and are descriptive. Eleven tests in all, none adjusted.

| GLM-5.3, paired, same 150 questions | Difference [95% paired bootstrap] | Gained / lost | Exact McNemar p |
|---|---|---|---|
| best (`0ae7a3e`) minus `full` | -0.053 [-0.120, +0.013] | 10 / 18 | 0.185 |
| best (`d13e908`) minus `full` | -0.040 [-0.113, +0.033] | 12 / 18 | 0.362 |
| `memory-lru-archive` minus `full` | -0.233 [-0.320, -0.147] | 7 / 42 | 3.62e-07 |
| `retrieval-dense` minus `full` | -0.087 [-0.160, -0.013] | 9 / 22 | 0.0294 |
| best (`d13e908`) minus `memory-lru-archive` | +0.193 [+0.107, +0.280] | 38 / 9 | 2.49e-05 |
| best (`0ae7a3e`) minus `memory-lru-archive` | +0.180 [+0.093, +0.267] | 38 / 11 | 1.42e-04 |
| best (`d13e908`) minus `retrieval-dense` | +0.047 [-0.007, +0.107] | 13 / 6 | 0.167 |
| best (`0ae7a3e`) minus `retrieval-dense` | +0.033 [-0.027, +0.093] | 14 / 9 | 0.405 |
| best (`d13e908`) minus `evidence` | -0.093 [-0.153, -0.033] | 4 / 18 | 0.00434 |
| best (`0ae7a3e`) minus `evidence` | -0.107 [-0.160, -0.053] | 2 / 18 | 4.02e-04 |
| best (`0ae7a3e`) minus best (`d13e908`) | -0.013 [-0.047, +0.020] | 2 / 4 | 0.688 |

<!-- source: [G46] comparison table; the same values, rounded, in [I46a] and [I46b] -->

| Qwen3.6-35B-A3B, same 150 questions | Gained / lost | Exact McNemar p |
|---|---|---|
| best minus `memory-lru-archive` | 33 / 6 | < 0.001 |
| best minus `retrieval-dense` | 18 / 3 | 0.0015 |
| best minus `memory-lru-archive-dense` (quotes from the whole record) | 7 / 4 | 0.55 |
| best with the note-writing fix minus without | 2 / 2 | not stated |
| best minus `full` | unpaired: 0.780 against 0.720, intervals overlap | — |

<!-- source: [RL] "What each addition bought" bullets; "Note-writing replies that could not be read" -->

TODO(TyMcMan): [RL] compares Qwen with `full` unpaired, lacking #37's per-question grades,
which have since been sent ([I46a]). Run the fixed test for Qwen too.

**Findings.**
- **The before-and-after gain replicates on a second model:** 18 points over the old harness
  on GLM at `0ae7a3e` (38 gained, 11 lost; 19 points at `d13e908`), 18 on Qwen (33 gained, 6 lost).
- **On Qwen, the best harness reads under 2% of the history and scores 6 points above
  `full`,** 5 below the ceiling. Unpaired and with overlapping intervals, this is "at least as
  good", not "better".
- **On GLM, the harness does not beat `full`:** 5.3 points below (10 gained, 18 lost,
  p = 0.185). GLM is only 5 points under its ceiling with the whole history, so there is
  little room. Across the two models, the harness helps where long context hurts the model,
  not on a model that handles it.
- **Harness against plain search:** on Qwen the notes add to retrieval (18 gained, 3 lost,
  p = 0.0015), in multi-session (0.700 against 0.475) and temporal-reasoning (0.600 against
  0.450). On GLM this is not established (+3.3 points, 14 / 9, p = 0.405).
- **Temporal-reasoning is GLM's weak spot:** 0.650 with the harness, 0.875 with `full`, 0.675
  with `retrieval-dense`.
- **Qwen at `medium`:** the best condition scored 0.813 [0.747, 0.873], between `full`
  (0.773) and the ceiling (0.873) at `medium`; unpaired. TODO(TyMcMan): confirm this run's
  output room (the `medium` baselines had 131,072 tokens).
- No harness condition has been run on the held-out 350.

**Cost.** GLM: $32 at `flex` list prices for the three `d13e908` conditions and a 5-question
smoke test, about $16 (6,900 note-writing calls) per harness condition; about $3 for the
`0ae7a3e` rerun, which reused cached notes. Qwen: about $18 for its runs of 2026-12-01 and
2026-12-02 (excluding the older `memory-lru` and `memory-lru-archive` runs), $8 of it the
`medium` run. TODO(TyMcMan): Qwen cost per condition.

**Run problems (GLM).**
- **Expired background responses.** At `d13e908`, 4 of 150 best-condition questions failed
  with a 404: the machine slept for several hours, and Sail drops a finished background
  result that is not collected in time. #49 kept the other 146 answers, and a rerun answered
  the 4.
- **Embedding recall differed between runs.** The rerun reused only 78 of the 146 cached
  answers: every note-writing call hit the cache, but for 68 questions the recalled text
  differed. Recall rebuilt from cached calls in separate processes matches the rerun exactly,
  so the scored run is consistent with itself. The encoder runs on `mps`, shared by 32 worker
  threads; we suspect GPU numerics flipping near-ties in the ranking, but have not proven it.
  Pinning the encoder to `cpu`, or caching embeddings, would make runs repeatable.

<!--
Open items carried from the outline:
- TODO(TyMcMan): where these sections live (tom05919's question).
- TODO(TyMcMan): the outline's harness rows (Qwen `memory-lru`; `medium` and DeepSeek at `minimal` "if the harness gains") were replaced by the conditions above. DeepSeek has no harness run in the sources.
-->
