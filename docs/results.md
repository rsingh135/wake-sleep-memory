# Results log

Aggregate numbers only. Per-decision records live in `runs/` (gitignored: they contain
dataset text). Add a dated entry per experiment; keep older entries for comparison.


## 2026-12-12: checks a reviewer would ask for: noise, judge, baselines, ablations, and who limits the score (dev)

Variant `s`, dev 150 (set `160d15d13ba2`), 2,000 / 2,000 unless said, same Opus 5.5 judge.
Qwen3.6-35B-A3B at `medium` on tier `flex`; Kimi-K3.1-Pro at `minimal` on `asap`. "Text
harness" is `memory-lru-archive-dense-record`.

### Run-to-run noise

The text harness answered five times from the same cached notes (the answers are not
deterministic at temperature 0 on this endpoint):

| Text harness, Qwen `medium` | Accuracy |
|---|---|
| rerun (2026-12-07) | 0.813 |
| v2 | 0.813 |
| rerun 3 | 0.780 |
| rerun 4 | 0.840 |
| rerun 5 | 0.827 |
| mean, standard deviation | 0.815, 0.022 |

Between two runs of one condition, questions that change grade: text 8 of 150, optical-head
6 of 150 and 14 of 350 (held-out), optical-same 8 of 150, Kimi text 1 of 150.

- **One dev run of Qwen says where a condition is to within about 4 points either way.**
  `-excerpts` (0.827, 0.813, 0.813 and 0.820 over four runs: mean 0.818 against the text
  harness's 0.815), `-pages` (0.813) and `-pages-nav` (0.787) are all inside the spread of
  the text harness itself. So is `-optical-head` on dev at
  0.860 against a best text run of 0.840; what speaks for it is the paired held-out result
  (2026-12-08), not dev.

### Judge

Six batches (two full runs, 300 answers) were graded a second time by fresh graders with
the same instructions: 297 of 300 verdicts the same, and the two runs' accuracies moved by
+0.007 and 0.000. No human labels yet.

### Baselines and ablations at `medium`

| Condition | What it is | Billed input | Accuracy [95% CI] | Multi-session (40) | Temporal (40) |
|---|---|---|---|---|---|
| `none` | the question alone | 139 | 0.080 [0.040, 0.127] | 0.10 | 0.10 |
| `memory-lru-dense` | notes only, evicted notes deleted | 2,196 | 0.440 [0.367, 0.520] | 0.30 | 0.45 |
| `retrieval-dense` | quotes only, no notes | 2,181 | 0.747 [0.680, 0.813] | 0.57 | 0.68 |
| `memory-lru-archive-dense` | quotes only from the conversations behind the notes shown, notes half the recall | 2,225 | 0.793 [0.727, 0.860] | 0.80 | 0.70 |
| text harness (5 runs) | | 2,218 | 0.815 mean | 0.70 to 0.80 | 0.72 to 0.78 |
| `evidence` | every session the dataset marks, no budget (median 6,802 tokens) | 6,070 | 0.867 [0.807, 0.920] | 0.80 | 0.80 |

- **Nothing is answered from the model's own knowledge:** `none` is right on 12 of 150, the
  abstention questions and little else.
- **The harness is about 7 points over plain retrieval at the same budget,** mostly on
  multi-session questions, and about 5 under an oracle that reads three times as much.
- **Deleting what is evicted costs almost half the score** (0.440). The archive is what
  makes the design work: sleep that demotes, not sleep that forgets.
- Whether quotes come from the whole record or only from behind the notes shown is not
  separable (0.793 against a mean of 0.815), as at `minimal` (2026-12-02).

### Who limits the score: the memory or the reader

Kimi answers from the recall the Qwen harness produced (notes written and recalled by Qwen
at `medium`; only the answering model changes), and from the oracle.

| Memory written by | Read by | Accuracy [95% CI] |
|---|---|---|
| Qwen | Qwen | 0.813 (mean of 5: 0.815) |
| Qwen | Kimi | 0.880 [0.827, 0.927] |
| Kimi | Kimi (2026-12-03) | 0.920 [0.873, 0.960] |
| oracle | Qwen | 0.867 [0.807, 0.920] |
| oracle | Kimi | 0.940 [0.900, 0.973] |

- **A stronger reader on the same memory gains 7 points:** Kimi against Qwen on Qwen's
  recall, 12 gained / 2 lost (exact McNemar p = 0.013). Kimi reading Qwen's 2,000 tokens
  scores at least as well as Qwen reading the oracle's 6,000.
- **The writer matters too:** Kimi on its own notes is 4 points above Kimi on Qwen's notes
  (9 / 3, p = 0.15, not separable on 150 questions).
- Each model's harness is within 2 to 5 points of its own oracle (Kimi 0.920 against
  0.940; Qwen 0.815 against 0.867).

### Why the text harness is wrong when it is wrong

The 28 misses of the 2026-12-07 text run, each read against the recall the model saw, by
one reader (an Opus subagent; not checked by a second):

| Primary cause | Questions |
|---|---|
| Says it does not know though the recall has the answer | 6 |
| Only part of the evidence in the recall | 6 |
| Date arithmetic | 4 |
| Counting or adding up | 3 |
| Uses the old value though the new one is there | 3 |
| Evidence absent from the recall | 2 |
| Generic answer to a preference question | 2 |
| Misread | 1 |
| Grade doubtful | 1 |

- **20 of the 28 had every fact the answer needs in the recall.** The 8 that did not are
  multi-session and temporal questions about counts and order.
- In about 6, a note was wrong (two things merged, an event in the wrong month, an old
  value kept) and the model followed the note though a correct quote was beside it.

### Billed tokens

Billed input per question at the same 2,000-token recall, Qwen `medium`: text 2,218,
`-pages` 2,205, `-optical-head` 2,165, `-excerpts` 2,456. Only `-excerpts` ran over text.

- Limits: dev only; one run of each new condition; the judge check is machine against
  machine; the error table is one reader's.
- Cost: $2.99 (the Kimi oracle run reads 6,000 tokens a question and is most of it). The
  last two `-excerpts` reruns were graded after the rest and added on 2026-12-12.


## 2026-12-10: quotes at two resolutions, `-excerpts` (dev)

Qwen3.6-35B-A3B, variant `s`, 2,000 / 2,000, tier `flex`, dev 150, effort `medium`, the
cached `medium` notes, same Opus 5.5 judge. `-excerpts` is the text harness with its quotes
at two resolutions: half of the room for quotes holds the most relevant passages whole, as
before, and every passage after them is cut to the sentences that say most about the
question (about 30 tokens, with its date and speaker). The words are the record's own, and
no model call is added. Notes are unchanged.

| Condition | Quotes a question | Evidence turns quoted | of them as an excerpt only | Billed input | Accuracy [95% CI] | Multi-session (40) | Temporal (40) | Knowledge-update (23) |
|---|---|---|---|---|---|---|---|---|
| text harness, rerun (2026-12-07) | 16 | 183 of 266 | | 2,218 | 0.813 [0.753, 0.873] | 0.750 | 0.775 | 0.783 |
| text harness, v2 | 16 | 183 of 266 | | | 0.813 [0.747, 0.873] | 0.750 | 0.775 | 0.783 |
| `-excerpts` | 32 (9 whole) | 211 of 266 | 53 | 2,456 | 0.827 [0.760, 0.887] | 0.800 | 0.725 | 0.870 |

| `-excerpts` against | Gained / lost | where it quoted more evidence (25) | same evidence, some now an excerpt (19) | same (106) |
|---|---|---|---|---|
| text rerun | 6 / 4 | 1 / 0 | 1 / 1 | 4 / 3 |
| text v2 | 7 / 5 | 2 / 0 | 0 / 2 | 5 / 3 |

- **A tie with text: 0.827 against 0.813, two questions, 6 gained and 4 lost.** Twice as many
  quotes fit and 28 more evidence turns reach the model (more than the image tail's 201),
  and the answers barely move. As with the image tail, more evidence quoted is not what was
  missing: on the 25 questions that gained evidence only 5 were wrong from text, and 1 or 2
  of them turned right.
- Cutting evidence to an excerpt did little harm: of the 19 questions where a turn that
  text quoted whole is now an excerpt, 1 or 2 were lost and 0 or 1 gained.
- Most of what changed is on the 106 questions whose evidence is quoted the same, which is
  what two runs of one condition also do.
- **The budget is not quite equal.** The recall is within 2,000 by the harness's count, but
  the answer call billed 2,456 input tokens against 2,218: the dates and speaker names that
  open every excerpt cost more real tokens than the count gives them. So `-excerpts` had
  about 240 tokens more than text and still only tied.
- Limits: one run, dev only, one model, a fixed half-and-half split.
- Cost: $0.09.


## 2026-12-09: memory as pages, `-pages` and `-pages-nav` (dev)

Qwen3.6-35B-A3B, variant `s`, 2,000 / 2,000, tier `flex`, dev 150, effort `medium`, the
cached `medium` notes, same Opus 5.5 judge. `-pages` is the text harness with one more step
at sleep: one call at effort `minimal` files each new note onto at most two pages by
subject. Recall takes notes in rank order as before, but a note on a page brings its whole
page (oldest first) while it fits the note share. `-pages-nav` also shows the model the
page index first and lets it open up to 3 pages. Quotes and budget are unchanged. The two
text rows are the existing runs of the same harness.

| Condition | Evidence notes shown | Notes shown | Accuracy [95% CI] | Multi-session (40) | Temporal (40) | Knowledge-update (23) |
|---|---|---|---|---|---|---|
| text harness, rerun (2026-12-07) | 243 of 266 | 1,930 | 0.813 [0.753, 0.873] | 0.750 | 0.775 | 0.783 |
| text harness, v2 | 243 of 266 | 1,930 | 0.813 [0.747, 0.873] | 0.750 | 0.775 | 0.783 |
| `-pages` | 243 of 266 | 1,822 | 0.813 [0.753, 0.873] | 0.725 | 0.750 | 0.826 |
| `-pages-nav` | 233 of 266 | 1,833 | 0.787 [0.720, 0.853] | 0.675 | 0.700 | 0.826 |

| Comparison | Gained / lost |
|---|---|
| `-pages` vs text rerun | 5 / 5 |
| `-pages` vs text v2 | 5 / 5 |
| `-pages-nav` vs text rerun | 5 / 9 |
| `-pages-nav` vs text v2 | 5 / 9 |
| `-pages-nav` vs `-pages` | 1 / 5 |

- **Pages tie text: 0.813 against 0.813, 5 gained and 5 lost.** Filing changes which
  neighbours a relevant note arrives with, not whether it arrives: the same 243 evidence
  notes are shown. Multi-session and temporal are each one question lower, which is noise at
  40 questions.
- **Letting the model open pages is worse: 0.787, 1 gained and 5 lost against `-pages`.**
  The opened pages come first in the note share and push out ranked notes; 10 fewer
  evidence notes are shown. On 102 of 150 questions the recall was identical to `-pages`
  (the answers came from the response cache), so the whole change is in 48 questions.
- No filing reply was unusable. Filing at `minimal` is loose: a page is often named after
  its first note and then used as a catch-all, so "the whole page" holds unrelated notes.
  That is the first thing to fix before judging the idea.
- Limits: one run per condition, dev only, one model; the differences from text are inside
  run-to-run noise (the two text runs differ on several questions at the same accuracy).
- Cost: $0.56 ($0.36 filing, $0.09 navigation, $0.11 answers), plus about $0.13 of smoke
  tests. Filing is 5,875 calls and most of the wall time (about 2 hours a run).


## 2026-12-09: where the `-optical-head` gain on Qwen comes from (no new runs)

A split of the 2026-12-07 and 2026-12-08 dev runs by what recall quoted, to ask why Qwen
gains and DeepSeek and Kimi do not. Evidence turns are the dataset's labels, read from the
traces; "all evidence" means every labelled turn of the question was quoted (143 answerable
questions with labels per model).

| Model (answer effort) | Evidence turns quoted, text / optical | Questions where optical quoted more: gained / lost | Questions with the same evidence: gained / lost |
|---|---|---|---|
| Qwen (`medium`), optical run 1 | 183 / 201 of 266 | 17: 1 / 2 | 133: 9 / 1 |
| Qwen (`medium`), optical run 2 | 183 / 201 | 17: 2 / 2 | 133: 10 / 3 |
| DeepSeek (`medium`) | 183 / 198 | 15: 1 / 0 | 135: 2 / 4 |
| Kimi (`minimal`) | 184 / 204 | 19: 1 / 3 | 131: 2 / 2 |

| Accuracy when all evidence was quoted | Text | Optical |
|---|---|---|
| Qwen | 0.822 (90) | 0.892 and 0.912 (102) |
| DeepSeek | 0.933 (90) | 0.940 (100) |
| Kimi | 0.956 (91) | 0.952 (104) |

- **The Qwen gain is not from the extra evidence.** On the 17 questions where the images
  let recall quote more labelled turns, optical wins and loses about equally. The gain is
  on the 133 questions where both arms quoted the same evidence.
- **It is Qwen answering better from evidence it already had:** 0.82 to about 0.90 when
  everything was quoted. DeepSeek and Kimi are at 0.93 and 0.96 there from text, so the
  same change has nothing to move.
- Qwen writes about a fifth more output with the image tail at `medium` (1,353 tokens
  against 1,122, mostly reasoning); DeepSeek's and Kimi's output lengths do not change.
  Longer reasoning is the likeliest cause, not shown: no run varies it alone.
- This corrects the reading in the entries below that the image tail helps by fitting more
  evidence into the budget. It fits more, on all three models, and that is not what helps.
- Limits: after-the-fact split of existing runs; the Qwen text arm here is its rerun.


## 2026-12-08: `-optical-head` on a third model, Kimi-K3.1-Pro (dev)

Kimi-K3.1-Pro, variant `s`, 2,000 / 2,000, tier `asap`, dev 150, effort `minimal` (its
`minimal` and `medium` are one level), the cached `minimal` notes, same Opus 5.5 judge.
`-optical-head-kimi` is `-optical-head` at Verdana 8px, the smallest this model read back
as well as text (2026-12-05); it takes 8 images a request. The image tail bills 0.47 per
token of the text drawn, measured on 12 dev questions; the budget charges 0.50. The text
harness was answered a second time past the response cache. GLM-5.3 was to be the fourth
model, but the endpoint refuses it images.

| Condition | Billed input | Output tokens | Evidence turns quoted | Accuracy [95% CI] | Temporal (40) |
|---|---|---|---|---|---|
| text harness (2026-12-03) | 2,042 | 120 | 184 of 266 | 0.920 [0.873, 0.960] | 0.875 |
| text harness, rerun | 2,042 | 118 | 184 of 266 | 0.913 [0.867, 0.953] | 0.875 |
| `-optical-head-kimi` | 2,078 | 120 | 204 of 266 | 0.907 [0.860, 0.947] | 0.825 |

| Comparison | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| optical vs text | 3 / 5 | -0.013 [-0.053, +0.020] | 0.73 |
| optical vs text rerun | 3 / 4 | -0.007 [-0.040, +0.027] | 1.0 |
| text rerun vs text | 0 / 1 | -0.007 [-0.020, 0.000] | 1.0 |

- **No gain on Kimi either: a tie, a question or two below text.** With DeepSeek that makes
  two models where the image tail quotes more evidence (204 against 184 turns here) and the
  answers are no better. The gain is Qwen's so far.
- Kimi is the model that reads the smallest font and answers best from text (0.92), so
  there is little left to gain; its temporal score is 2 questions lower with images, as on
  DeepSeek.
- Limits: one optical run, dev only; the optical arm billed 36 tokens more per question
  than text, so the charge of 0.50 is slightly low.
- Cost: $1.41, calibration included.


## 2026-12-08: `-optical-head` on a second model, DeepSeek-V4.1-Flash (dev)

Whether the Qwen result carries to another model. DeepSeek-V4.1-Flash-1017, variant `s`,
2,000 / 2,000, tier `asap`, dev 150, the cached `minimal` notes in every run, same Opus 5.5
judge, one run each. `-optical-head-deepseek` is `-optical-head` as this model needs it:
Verdana 14px (the smallest it reads back as well as text, 2026-12-05) and at most 6 images a
request, which is all it takes. Its image tail bills 0.65 per token of the text drawn,
measured on 40 dev questions, against 0.60 for Qwen at 12px; the budget charges 0.68.

| Condition | Effort | Billed input | Output tokens | Accuracy [95% CI] | Temporal (40) |
|---|---|---|---|---|---|
| text harness (2026-12-03) | `minimal` | 1,998 | 50 | 0.853 [0.793, 0.907] | 0.825 |
| `-optical-head-deepseek` | `minimal` | 1,989 | 48 | 0.853 [0.793, 0.913] | 0.800 |
| text harness | `medium` | 2,023 | 144 | 0.887 [0.833, 0.933] | 0.875 |
| `-optical-head-deepseek` | `medium` | 2,014 | 161 | 0.880 [0.827, 0.927] | 0.825 |

| Comparison | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| optical vs text, `minimal` | 2 / 2 | 0.000 [-0.027, +0.027] | 1.0 |
| optical vs text, `medium` | 3 / 4 | -0.007 [-0.040, +0.027] | 1.0 |
| text, `medium` vs `minimal` | 10 / 5 | +0.033 [-0.013, +0.087] | 0.30 |
| optical, `medium` vs `minimal` | 7 / 3 | +0.027 [-0.013, +0.067] | 0.34 |

- **The gain does not carry over: a tie with text at both efforts.** On Qwen the same
  condition was +4.7 points on dev at `medium`.
- **The images buy less here.** The optical arm quotes 198 of 266 evidence turns against 183
  for text, about a fifth more text for the same billed input, because this model bills
  small images at more than their share of pixels and takes fewer of them.
- **No sign of the terse answers Qwen gave on images at `minimal`:** 48 output tokens
  against 50, and the same score.
- Reasoning at answer time points the same way as on Qwen (+3.3 and +2.7 points) but is not
  significant on 150 questions.
- Limits: one run per arm, dev only, one further model; the rendering differs from Qwen's
  (14px, 6 images), so this is the condition as each model can take it, not the same pixels.
- Cost: about $0.13, calibration included.


## 2026-12-08: a second held-out draw of `-optical-head`

The held-out `-optical-head` run of 2026-12-07, answered again past the response cache.
Qwen3.6-35B-A3B, variant `s`, 2,000 / 2,000, tier `flex`, answers at `medium`, the cached
`minimal` notes, same Opus 5.5 judge, held-out 350 (set `4bdebd0c6aa9`).

| Condition | Draw 1 | Draw 2 [95% CI] | Verdicts that flipped |
|---|---|---|---|
| text harness with reasoning | 0.851 (`medium`) | 0.843 [0.806, 0.880] (`high`) | 4 up, 7 down |
| `-optical-head` | 0.871 | 0.871 [0.837, 0.906] | 7 up, 7 down |

| `-optical-head` vs text | Gained / lost | Difference | Exact McNemar p |
|---|---|---|---|
| draw 1 vs text `medium` | 16 / 9 | +0.020 | 0.23 |
| draw 1 vs text `high` | 16 / 6 | +0.029 | 0.052 |
| draw 2 vs text `medium` | 18 / 11 | +0.020 | 0.27 |
| draw 2 vs text `high` | 19 / 9 | +0.029 | 0.087 |
| mean of both draws, each arm | | +0.024 [0.000, +0.050] | |

- **The held-out lead repeats at the same size:** 0.871 twice against 0.851 and 0.843, ahead
  in all four pairings by 2.0 to 2.9 points, none significant alone.
- **Averaged over both draws the difference is +2.4 points with an interval that reaches
  zero** (paired bootstrap over questions, 10,000 resamples; 3% of them at or below zero).
- Questions `-optical-head` got right in both draws and text wrong in both: 9 (multi-session
  4, knowledge-update 3, two others). The reverse: 5.
- Limits: the averaged comparison was chosen after seeing the first three runs; the second
  text draw is the `high` run, which behaves as `medium` on this endpoint (entry below) but
  is not a rerun under the same label; the four pairings share runs and are not independent
  tests; one model.
- One answer in the rerun was cut off (counted wrong). Cost: $0.22.


## 2026-12-08: optical memory at `medium`: reruns, what each part of `-optical-head` is worth, and effort `high`

Three follow-ups to the 2026-12-07 entry. Qwen3.6-35B-A3B, variant `s`, 2,000 / 2,000, tier
`flex`, same Opus 5.5 judge. Dev runs use the cached `medium` notes, the held-out run the
cached `minimal` ones, as before.

### Reruns of the optical arms (dev 150, answers again past the response cache)

| Condition | First run | Rerun [95% CI] | Verdicts that flipped |
|---|---|---|---|
| text harness (2026-12-07) | 0.813 | 0.813 [0.753, 0.873] | 4 up, 4 down |
| `-optical-same` | 0.840 | 0.827 [0.767, 0.887] | 3 up, 5 down |
| `-optical-head` | 0.860 | 0.860 [0.800, 0.913] | 3 up, 3 down |

| Comparison (reruns) | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| `-optical-head` vs text | 12 / 5 | +0.047 [-0.007, +0.100] | 0.14 |
| `-optical-same` vs text | 7 / 5 | +0.013 [-0.033, +0.060] | 0.77 |
| `-optical-head` vs `-optical-same` | 9 / 4 | +0.033 [-0.013, +0.080] | 0.27 |

### `-optical-head` with one part taken away (dev 150, one run each)

`-optical-head-no-text` puts every quote in an image, `-no-days` fills the images top to
bottom instead of one per day, `-no-line` drops the line on reading the images exactly.
Gained / lost is against the first `-optical-head` run; against its rerun the counts are
5 / 10, 3 / 8 and 3 / 6.

| Condition | Billed input | Output tokens | Accuracy [95% CI] | Temporal (40) | Gained / lost | p |
|---|---|---|---|---|---|---|
| `-optical-head` | 2,165 | 1,353 | 0.860 [0.800, 0.913] | 0.825 | | |
| `-optical-head-no-line` | 2,141 | 1,218 | 0.840 [0.780, 0.900] | 0.800 | 4 / 7 | 0.55 |
| `-optical-head-no-text` | 2,050 | 1,697 | 0.827 [0.767, 0.887] | 0.725 | 5 / 10 | 0.30 |
| `-optical-head-no-days` | 2,134 | 1,399 | 0.827 [0.760, 0.887] | 0.750 | 2 / 7 | 0.18 |
| text harness (rerun) | 2,218 | 1,122 | 0.813 [0.753, 0.873] | 0.775 | | |

### Effort `high` (text harness)

| Questions | `medium` | `high` [95% CI] | Gained / lost | p | Output tokens, `medium` / `high` |
|---|---|---|---|---|---|
| dev 150 | 0.813 | 0.820 [0.760, 0.880] | 3 / 2 | 1.0 | 1,122 / 1,091 |
| held-out 350 | 0.851 | 0.843 [0.806, 0.880] | 4 / 7 | 0.55 | 1,147 / 1,159 |

| Held-out comparison against the `high` run | Gained / lost | Difference [95% CI] | p |
|---|---|---|---|
| text at `high` vs text at `minimal` | 26 / 12 | +0.040 [+0.006, +0.074] | 0.034 |
| `-optical-head` at `medium` vs text at `high` | 16 / 6 | +0.029 [+0.003, +0.057] | 0.052 |

- **The `-optical-head` gain on dev repeats:** 0.860 in both runs against 0.813 in both text
  runs, +4.7 points, p = 0.09 and 0.14. `-optical-same` is a tie with text (1 to 3 points)
  at a third less input.
- **No one part of `-optical-head` carries it.** Each removal lands between the text harness
  and the whole condition, none significantly below it. The text head and the image per day
  are each worth about 3 points here and the reading line about 2; without the text head or
  the days it is the temporal questions that go (0.825 to 0.725 and 0.750). On 150
  questions these sizes are an indication only.
- **`high` is not a higher effort for this model on this endpoint.** It is sent, and Qwen
  reasons no longer than at `medium` and scores the same, so its thinking looks on or off.
  Whether more reasoning than `medium` helps needs another model.
- **The two `high` runs therefore serve as second draws of the text harness with reasoning.**
  Held-out, reasoning against none is +4.0 points (p = 0.034) after +4.9 (p = 0.008), and
  `-optical-head` is ahead of this draw too (16 / 6) as of the first (16 / 9). The optical
  run is the same one in both, so these are not two independent tests.
- Cut-off answers (the reasoning used all its room, counted wrong): 2 in `-no-text`, 1 in
  `-no-line`, 1 in the `-optical-same` rerun, none elsewhere.
- Limits: one model; ablation arms run once; `-no-days` is billed at the plain image rate, so
  it also quotes a little more than the condition it is compared with.
- Cost: about $0.80 for the eight runs.


## 2026-12-07: optical memory when the answering model reasons, dev and held-out

Follow-up to the 2026-12-05 entry, which ran everything at effort `minimal`. Same conditions,
unchanged, with the answers at effort `medium` and no added prompt line. Qwen3.6-35B-A3B,
variant `s`, 2,000 / 2,000, tier `flex`, same Opus 5.5 judge, one answer per question per run.

### Dev 150 (set `160d15d13ba2`), notes and answers at `medium`

Notes are the cached ones of the 2026-12-02 `medium` harness run. The text harness was
answered again past the response cache, so the comparison is same-day and has a noise
estimate.

| Condition | Billed input | Output tokens | Accuracy [95% CI] | Temporal (40) | Abstention (12) |
|---|---|---|---|---|---|
| `memory-lru-archive-dense-record` (text), 2026-12-02 | 2,218 | 1,135 | 0.813 [0.747, 0.873] | 0.775 | 10 |
| the same, answers rerun past the cache | 2,218 | 1,122 | 0.813 [0.753, 0.873] | 0.775 | 11 |
| `-optical-same` (the text arm's quotes at 12px) | 1,453 | 1,494 | 0.840 [0.773, 0.893] | 0.775 | 11 |
| `-optical-head` (best quotes as text, more as images) | 2,165 | 1,353 | 0.860 [0.800, 0.913] | 0.825 | 11 |

| Comparison | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| text rerun vs text | 4 / 4 | 0.000 [-0.033, +0.040] | 1.0 |
| `-optical-same` vs text rerun | 9 / 5 | +0.027 [-0.020, +0.073] | 0.42 |
| `-optical-head` vs text rerun | 10 / 3 | +0.047 [0.000, +0.093] | 0.09 |
| `-optical-head` vs text (2026-12-02) | 11 / 4 | +0.047 [0.000, +0.100] | 0.12 |
| `-optical-same` at `medium` vs at `minimal` | 19 / 6 | +0.087 [+0.027, +0.153] | 0.015 |
| `-optical-head` at `medium` vs at `minimal` | 21 / 8 | +0.087 [+0.020, +0.153] | 0.024 |

### Held-out 350 (set `4bdebd0c6aa9`), answers at `medium`, notes at `minimal`

The conditions were fixed on dev before this run. The notes are the cached `minimal` ones of
the 2026-12-03 held-out run (`--note-effort minimal`, new flag): writing them again at
`medium` was estimated at $15 to $18. So this is not the dev setup exactly; both arms share
the same notes, and the text row at `minimal` is the 2026-12-03 run.

| Condition | Accuracy [95% CI] | Evidence turns quoted |
|---|---|---|
| text harness, answers at `minimal` (2026-12-03) | 0.803 [0.760, 0.843] | n/a |
| text harness, answers at `medium` | 0.851 [0.814, 0.889] | 428 of 629 |
| `-optical-head`, answers at `medium` | 0.871 [0.834, 0.906] | 467 of 629 |

| Question type (n) | text `medium` | `-optical-head` `medium` |
|---|---|---|
| single-session-user (49) | 0.959 | 0.959 |
| single-session-assistant (39) | 0.949 | 0.923 |
| single-session-preference (21) | 0.571 | 0.619 |
| multi-session (93) | 0.753 | 0.785 |
| temporal-reasoning (93) | 0.903 | 0.892 |
| knowledge-update (55) | 0.873 | 0.964 |
| answerable (332) | 0.852 | 0.870 |
| abstention (18) | 0.833 | 0.889 |

| Comparison | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| `-optical-head` vs text, both `medium` | 16 / 9 | +0.020 [-0.009, +0.049] | 0.23 |
| text at `medium` vs text at `minimal` | 27 / 10 | +0.049 [+0.017, +0.083] | 0.008 |
| `-optical-head` at `medium` vs text at `minimal` | 36 / 12 | +0.069 [+0.031, +0.109] | 0.001 |

- **With reasoning the image side effect goes away.** At `minimal` the image arms answered
  tersely, skipped date arithmetic and guessed where they should decline (2026-12-05). At
  `medium`, with no change to the prompt, temporal questions go from 0.500 to 0.775 and 0.825
  on dev (24 gained, 0 lost over the two arms) and abstention is back to 11 of 12.
- **Optical is then ahead of text, by a little, and not significantly:** +4.7 points on dev
  (p = 0.09), +2.0 held-out (p = 0.23). The direction is the same in both; the held-out gain
  is in knowledge-update (5 gained, 0 lost) and multi-session (6 / 3). It quotes more of the
  evidence for the same input tokens (467 against 428 evidence turns held-out).
- **It is not cheaper at `medium`.** Qwen reasons 20 to 30% longer when images are in the
  prompt and output costs 8 times input, so a question costs about 15% more ($0.65 against
  $0.57 per 1,000 on dev) even where the input is a third smaller.
- **Answering at `medium` from notes written at `minimal` is worth 5 points held-out**
  (27 gained, 10 lost, p = 0.008), mostly temporal (12 / 2) and multi-session (10 / 3). No
  note is rewritten, so this costs only the answering model's reasoning.
- The prompt line of 2026-12-05 that asks for the working does at `minimal` about what
  `medium` does without it (text harness on dev: 0.807 with the line, 0.813 at `medium`). It
  is a reader prompt shaped by this benchmark's date questions, not part of the memory, and
  is not adopted.
- Noise: the dev rerun flipped 8 of 150 verdicts, net zero. The optical arms were each run
  once.
- Limits: one model. Dev and held-out differ in the effort the notes were written at.
  `-optical-head` changes three things at once (text head, an image per day, a line on
  reading). The discount is this endpoint's per-pixel billing.
- Cost: dev runs about $0.30, held-out $0.42.


## 2026-12-05: recalled quotes sent as images of text (optical memory), Qwen dev

Question: the endpoint bills an image by its pixels, and a page of text drawn small costs
fewer tokens than the text. Does the harness do better when it spends that discount on more
quotes, or as well when it keeps the same quotes and sends a smaller prompt? Branch
`optical/quotes-as-images`. Exploratory, dev split only; nothing here was run held-out.

### Readback test (`scripts/optical_kill_test.py`)

40 pages of dense-retrieval output (about 1,455 ruler tokens each), 357 fill-in-the-blank
questions on numbers, names and dates, scored by exact match on letters and digits. Billing
measured on Qwen: one input token per 32x32 pixels, plus about 2 per image. The pass bar was
set before the runs: at least 2x fewer tokens with at least 95% of the text arm's accuracy.

| Model | Text arm | Smallest rendering that kept 95% of it | Tokens saved |
|---|---|---|---|
| Qwen3.6-35B-A3B | 0.963 | Verdana 12px, 0.970 | 2.04x |
| DeepSeek-V4.1-Flash | 0.986 | Verdana 14px, 0.959 | 2.21x |
| Kimi-K3.1-Pro | 1.000 | Verdana 8px, 0.972 | 2.56x |

- The font matters: Verdana reads far better than Arial at small sizes. Dates fail first, and
  past about 3x every model collapses.
- Kimi left 9 of 40 pages incomplete at the smallest fonts. Some name questions can be
  guessed without the page (DeepSeek's blank arm: 0.30 on names).
- A first version of the questions ("which three words follow") was unreliable even as text
  (text arm 0.789) and was replaced before these numbers.

### LongMemEval, dev 150 (set `160d15d13ba2`), Qwen3.6-35B-A3B at `minimal`

Variant `s`, `--history-budget 2000 --store-budget 2000`, tier `flex`, same Opus 5.5 judge
(medium effort, Claude Code subagents), one answer per question per run. Notes are the cached
ones of the 2026-12-02 harness run, so every arm recalls from the same store. "Billed input"
is the endpoint's own count, mean per question. All comparisons are paired on the 150.

| Condition | Billed input | Accuracy [95% CI] | Temporal (40) | Abstention (12) |
|---|---|---|---|---|
| `memory-lru-archive-dense-record` (text) | 2,202 | 0.780 | 0.600 | 12 |
| the same, answers rerun past the cache | 2,204 | 0.767 | 0.600 | 11 |
| `-optical` (all quotes as 12px images, 2x the quotes) | 2,032 | 0.740 [0.673, 0.807] | 0.575 | 10 |
| the same, answers rerun past the cache | 2,032 | 0.740 | 0.575 | 10 |
| `-optical-14px` (1.4x the quotes) | 2,054 | 0.773 | 0.575 | 9 |
| `-optical-head` (best quotes as text, rest as images) | 2,148 | 0.773 [0.707, 0.833] | 0.500 | 8 |
| `-optical-same` (the text arm's quotes at 12px) | 1,440 | 0.753 [0.687, 0.820] | 0.500 | 8 |
| `-optical-14px-same` (the text arm's quotes at 14px) | 1,673 | 0.700 [0.627, 0.767] | 0.475 | 8 |
| `-worked` (text, prompt asks for the working) | 2,250 | 0.807 [0.747, 0.867] | 0.725 | 12 |
| `-optical-head-worked` | 2,194 | 0.813 [0.753, 0.873] | 0.725 | 11 |
| `-optical-same-worked` | 1,486 | 0.780 [0.713, 0.847] | 0.650 | 11 |

`-optical-head` keeps 40% of the room for quotes as text for the best-ranked ones, draws the
rest one image per day with the day in text above it, and adds a line on reading the images.
`-worked` ends the prompt with: "First list the dated facts from the record that you are
using, then work out the answer from them. If the record does not say what is asked, say that
you do not have that information."

| Comparison | Gained / lost | Difference [95% CI] | Exact McNemar p |
|---|---|---|---|
| `-optical` vs text | 9 / 15 | -0.040 [-0.107, +0.027] | 0.31 |
| `-optical-14px` vs text | 7 / 8 | -0.007 | 1.0 |
| `-optical-head` vs text | 9 / 10 | -0.007 [-0.067, +0.053] | 1.0 |
| `-optical-same` vs text | 6 / 10 | -0.027 [-0.080, +0.020] | 0.45 |
| `-optical-14px-same` vs text | 8 / 20 | -0.080 [-0.147, -0.013] | 0.036 |
| `-worked` vs text | 9 / 5 | +0.027 [-0.020, +0.080] | 0.42 |
| `-optical-head-worked` vs `-worked` | 8 / 7 | +0.007 [-0.040, +0.060] | 1.0 |
| `-optical-same-worked` vs `-worked` | 5 / 9 | -0.027 [-0.073, +0.020] | 0.42 |
| `-optical-same-worked` vs text | 9 / 9 | 0.000 [-0.053, +0.053] | 1.0 |
| text rerun vs text | 2 / 4 | -0.013 | 0.69 |
| `-optical` rerun vs `-optical` | 1 / 1 | 0.000 | 1.0 |

- **More quotes for the same tokens does not beat text.** The image arms quote more of the
  evidence (200 to 208 of 266 evidence turns, against 183) and score the same or lower. With
  the prompt held equal the two tie (`-optical-head-worked` 0.813, `-worked` 0.807).
- **The same quotes for fewer tokens costs little.** At 12px the prompt is about a third
  smaller (1,486 against 2,250 billed input tokens with the working asked for) for 0 to 3
  points, none of it significant at 150 questions; the direction is slightly negative in
  each pairing.
- **Images change how Qwen answers.** In every arm with images and without the added line it
  writes about a third as much on temporal questions (40 to 63 output tokens, against 160),
  works out fewer dates, and answers 2 to 4 of the 12 abstention questions it should
  decline. Asking for the working undoes most of this: temporal questions 9 gained, 0 lost
  for `-optical-head`, 8 gained, 2 lost for `-optical-same`.
- **Asking for the working helps the text harness too**, all of it on temporal questions
  (5 gained, 0 lost; 0.600 to 0.725). Not significant overall, and not yet run held-out.
- Where the evidence ranks (free check, cached notes): 183 of 266 evidence turns are within
  the first 1,455 ruler tokens of the passage ranking, 206 within 2,645; the questions
  `-optical` lost mostly had their evidence in the first 500.
- Unexplained: 14px did worse than 12px on the same quotes (6 / 14, p = 0.12), though 14px
  with more quotes scored 0.773.
- Limits: one model, one history size, single runs apart from the two reruns. The discount
  is this endpoint's per-pixel billing on Qwen; Kimi billed about 40% more per image. The
  endpoint takes at most 8 images a request. `-optical-head` changes three things at once.
- Cost: the ten LongMemEval runs about $0.20 together by token arithmetic; the readback
  test about $2 (almost all Kimi), not confirmed against the bill.


## 2026-12-03: the harness on the held-out 350 questions, and on DeepSeek (#51, #58)

### Held-out split: the harness beats plain retrieval and the whole history

The method was fixed as `memory-lru-archive-dense-record` before these runs and not changed
after. Held-out split, 350 questions, set `4bdebd0c6aa9`, variant `s`, Qwen3.6-35B-A3B at
`minimal`, `--history-budget 2000 --store-budget 2000`, same Opus 5.5 judge. Each question was
answered once per condition. `full` and `evidence` are the #37 held-out runs; their
per-question grades were shared by Ty, so every comparison is paired on the same 350.

| Condition | Accuracy [95% CI] |
|---|---|
| `retrieval-dense` | 0.671 [0.620, 0.723] |
| `full` (#37) | 0.709 [0.660, 0.754] |
| `memory-lru-archive-dense-record` | **0.803 [0.760, 0.843]** |
| `evidence` (#37) | 0.840 [0.800, 0.877] |

| Question type (n) | `retrieval-dense` | `full` | harness | `evidence` |
|---|---|---|---|---|
| single-session-user (49) | 0.939 | 0.857 | 0.959 | 0.980 |
| single-session-assistant (39) | 0.923 | 1.000 | 0.974 | 1.000 |
| single-session-preference (21) | 0.524 | 0.381 | 0.762 | 0.810 |
| multi-session (93) | 0.538 | 0.613 | 0.677 | 0.710 |
| temporal-reasoning (93) | 0.538 | 0.720 | 0.796 | 0.806 |
| knowledge-update (55) | 0.764 | 0.636 | 0.782 | 0.891 |
| answerable (332) | 0.657 | 0.705 | 0.798 | 0.840 |
| abstention (18) | 0.944 | 0.778 | 0.889 | 0.833 |

| Harness against | Gained / lost | Exact McNemar p |
|---|---|---|
| `retrieval-dense` | 66 / 20 | < 0.001 |
| `full` | 59 / 26 | < 0.001 |
| `evidence` | 24 / 37 | 0.12 |

- **The dev result holds on questions the method was not chosen on, and is larger:** 13 points
  over plain retrieval (dev: 10) and 9 over reading the whole history (dev: 6, unpaired).
- **It is not distinguishable from the evidence ceiling** (3.7 points below, p = 0.12).
- **Loss trace (332 answerable):** evidence recalled for 318 (257 correct), kept but not
  recalled for 13, noted then dropped for 1. With the evidence recalled, 61 are still wrong.
- 2 of 350 harness answers reached the 1,024-token cap; 1 note-writing reply was unusable.
  No identical answer was graded differently between the harness and `retrieval-dense` (0
  of 67).
- Cost of the two new runs: about $6.

### DeepSeek-V4.1-Flash and Kimi-K3.1-Pro, dev 150

Same harness, `minimal`, dev split (set `160d15d13ba2`), variant `s`, 2,000 / 2,000, Sail
tier `asap`, same judge, run with `longmemeval.run` (1,024-token answer cap). `full` and
`evidence` are the #43 rows, which were run uncapped; they are unpaired here. No answer in
these runs was cut off or refused.

| Condition | DeepSeek | Kimi |
|---|---|---|
| `retrieval-dense` | 0.747 [0.673, 0.813] | 0.813 [0.747, 0.873] |
| `memory-lru-archive-dense-record` | **0.853 [0.793, 0.907]** | **0.920 [0.873, 0.960]** |
| `full` (#43) | 0.760 [0.687, 0.827] | 0.933 [0.893, 0.967] |
| `evidence` (#43) | 0.873 [0.813, 0.920] | 0.947 [0.907, 0.980] |

- **On DeepSeek the harness beats plain retrieval:** 21 gained / 5 lost (p = 0.0025), with
  multi-session 0.825 against 0.625 and temporal-reasoning 0.825 against 0.575.
- **On Kimi too:** 19 gained / 3 lost (p < 0.001), with multi-session 0.875 against 0.675 and
  temporal-reasoning 0.875 against 0.700. Kimi reads the whole history well (`full` 0.933),
  and the harness on 2,000 tokens is 1.3 points below it, unpaired.
- Loss traces: evidence recalled for 128 of 138 answerable questions on DeepSeek (112
  correct) and 129 on Kimi (121 correct). No note-writing reply was unusable on Kimi.
- **Run-to-run difference:** Ty's run of the same DeepSeek `retrieval-dense` on another
  machine scored 0.720 (#58), 2.7 points below this one.
- Cost: about $4 for the DeepSeek pair and about $82 for the Kimi pair, nearly all of it
  note writing.

### 500-conversation histories on DeepSeek and GLM, all 150 dev questions (#59)

The Qwen long-history pair (entry of 2026-12-02) repeated on other models: `--variant m`,
set `160d15d13ba2`, `minimal`, 2,000 / 2,000, 1,024-token answer cap, same judge. DeepSeek
on tier `asap`, GLM on `flex`. No answer in any of the four runs was cut off or refused.

| `m`, dev 150, `minimal` | Overall [95% CI] | SS-user | SS-assistant | SS-preference | multi-session | temporal | knowledge-update | abstention |
|---|---|---|---|---|---|---|---|---|
| DeepSeek `retrieval-dense` | 0.567 [0.487, 0.647] | 0.714 | 0.824 | 0.444 | 0.450 | 0.350 | 0.870 | 0.833 |
| DeepSeek `memory-lru-archive-dense-record` | **0.720** [0.647, 0.793] | 0.952 | 0.824 | 0.556 | 0.600 | 0.650 | 0.826 | 0.917 |
| GLM-5.3 `retrieval-dense` | 0.633 [0.560, 0.713] | 0.810 | 0.824 | 0.778 | 0.450 | 0.475 | 0.870 | 1.000 |
| GLM-5.3 `memory-lru-archive-dense-record` | **0.727** [0.653, 0.800] | 0.905 | 0.824 | 0.889 | 0.600 | 0.575 | 0.913 | 0.833 |

- **DeepSeek, harness against `retrieval-dense`, paired: +0.153 [+0.093, +0.220], 25 gained
  / 2 lost, exact McNemar p < 0.0001.** Larger than on the 50-conversation histories
  (+0.107, 21 / 5) and than Qwen's on `m` (+0.080, 20 / 8).
- **The gain is again in temporal reasoning (+0.300) and multi-session (+0.150),** with
  single-session-user up 0.238.
- **DeepSeek's harness on `m` scores what its `retrieval-dense` scores on `s`** (0.720
  against 0.747): ten times the history costs plain retrieval 18 points and the harness 13.
- **Loss trace (DeepSeek harness, 138 answerable):** evidence recalled for 95 (81 correct);
  kept but not recalled for 40 (14 correct); never noted for 3. On `s` it was recalled for
  128, so recall, not note writing, is what the longer history costs.
- **GLM, harness against `retrieval-dense`, paired: +0.093 [+0.027, +0.160], 20 gained / 6
  lost, exact McNemar p = 0.009.** On the 50-conversation histories GLM's gain at `minimal`
  was not significant (+0.033, 14 / 9, p = 0.41). Multi-session is up 0.150 and temporal
  0.100; abstention drops from 12 of 12 to 10 of 12.
- **GLM on the 30-question subset (`779d9c00526f`) against the other machine's `full`:**
  harness 22 of 30, `retrieval-dense` 19, `full` 13 (0.433); harness against `full` 13
  gained / 4 lost, p = 0.049. Thirty questions, so a wide interval.
- **Loss trace (GLM harness, 138 answerable):** evidence recalled for 81 (75 correct); kept
  but not recalled for 56 (24 correct); never noted for 1. GLM recalls less of the evidence
  than DeepSeek (81 against 95) but answers more of the unrecalled questions.
- **All three models now gain on `m`:** Qwen +0.080 (20 / 8), DeepSeek +0.153 (25 / 2), GLM
  +0.093 (20 / 6).
- **Plain retrieval on `m` is close across the three models:** Qwen 0.573, DeepSeek 0.567,
  GLM 0.633.
- Cost: about $43 for all DeepSeek calls on 2026-12-03 and 2026-12-04, which includes the
  `s` pair (about $4); nearly all of the rest is note writing on `m`.
  GLM is not in the price table, so by hand from token counts at $0.40 / $1.80 per million:
  about $178 for both GLM runs, nearly all of it note writing (404M input tokens).


## 2026-12-03: the LongMemEval harness on ProAgentBench: no gain over `evict-lru`

`evict-lru-archive-dense-record` is the LongMemEval harness wired into the ProAgentBench
registry: `evict-lru` plus the archive, embedding recall, and quotes from the raw activity
record with a quarter of the recall for notes. Same settings as the 2026-11-28 runs it is
compared with: decision set `2082d12d8b8f` (1,994 decisions, 7 users), store 400 / recall
150, Haiku 5.5 decisions, prompt `evidence`. One run. Paired differences are harness minus
baseline with 95% bootstrap CIs (`evaluation.compare`); bold = CI excludes zero.

| Against | Decisions | AUROC | Accuracy | False alarm |
|---|---|---|---|---|
| `evict-lru` | all (1,994) | +0.008 [-0.011, +0.028] | +0.004 [-0.018, +0.028] | -0.010 [-0.040, +0.021] |
| `evict-lru` | fresh (733) | -0.011 [-0.050, +0.028] | +0.015 [-0.022, +0.050] | -0.042 [-0.086, +0.006] |
| `evict-lru` | in-window (1,261) | +0.002 [-0.022, +0.025] | -0.002 [-0.029, +0.028] | +0.022 [-0.024, +0.068] |
| `none` | all (1,994) | +0.003 [-0.014, +0.019] | **-0.020 [-0.039, -0.001]** | **-0.042 [-0.070, -0.014]** |
| `none` | fresh (733) | +0.019 [-0.012, +0.054] | +0.005 [-0.023, +0.037] | -0.024 [-0.060, +0.012] |
| `none` | in-window (1,261) | -0.002 [-0.024, +0.021] | **-0.034 [-0.059, -0.010]** | **-0.061 [-0.099, -0.019]** |

- **The additions that took LongMemEval from 0.400 to 0.780 change nothing here:** against
  `evict-lru` no difference on any reading. Harness AUROC 0.620, accuracy 0.583.
- **Against no memory it ranks no better and says yes less often:** AUROC is unchanged;
  accuracy and false alarms both fall because fewer decisions are answered yes (0.416 of
  decisions).
- **Limit: the budget.** At 150 recall tokens the harness shows one or two notes and two or
  three quoted activity lines (133 tokens per decision). It was run at 400 / 150 to pair
  with the existing runs; the 2,000 / 2,000 run is below.
- The store went over budget at 66 of 96 sleeps (7 of 7 users); 848 notes were demoted.
- Cost: about $0.90 (decisions $0.62).

### At the LongMemEval budgets (store 2,000 / recall 2,000)

The same two conditions at the budgets the harness uses on LongMemEval, same decision set,
model and prompt. `evict-lru` was rerun at 2,000 / 2,000 for the pair; `none` is the
2026-11-28 run (it has no memory, so no budget). One run each.

| Against | Decisions | AUROC | Accuracy | False alarm |
|---|---|---|---|---|
| `evict-lru` at 2,000 / 2,000 | all (1,994) | +0.009 [-0.007, +0.025] | +0.006 [-0.015, +0.025] | +0.019 [-0.008, +0.046] |
| `evict-lru` at 2,000 / 2,000 | fresh (733) | -0.027 [-0.061, +0.008] | +0.001 [-0.029, +0.031] | -0.018 [-0.055, +0.020] |
| `evict-lru` at 2,000 / 2,000 | in-window (1,261) | +0.006 [-0.017, +0.029] | +0.008 [-0.018, +0.034] | **+0.057 [+0.018, +0.096]** |
| `none` | all (1,994) | **+0.022 [+0.004, +0.041]** | -0.004 [-0.025, +0.018] | -0.031 [-0.061, +0.002] |
| `none` | fresh (733) | **+0.069 [+0.025, +0.110]** | +0.015 [-0.019, +0.049] | -0.006 [-0.048, +0.036] |
| `none` | in-window (1,261) | +0.009 [-0.014, +0.038] | -0.014 [-0.040, +0.010] | **-0.057 [-0.103, -0.015]** |

- **Still no gain over `evict-lru`:** AUROC 0.639 against 0.630 and accuracy 0.599 against
  0.593. The only interval that excludes zero is in-window false alarms, which rise. The
  archive and the quotes from the activity record add nothing the notes do not give.
- **With the larger budget, memory ranks a little better than no memory:** AUROC +0.022
  overall and +0.069 on fresh decisions (0.481 to 0.550), with accuracy unchanged. That
  gain is not specific to the harness: `evict-lru` at 2,000 / 2,000 has AUROC 0.630 overall
  and 0.577 on fresh decisions (unpaired against `none`; that pair was not computed).
- **So the budget mattered more than the harness here.** At 400 / 150 the harness did not
  move AUROC against `none`; at 2,000 / 2,000 it does, and plain `evict-lru` sits beside it.
- The harness put 1,921 memory tokens in each decision prompt (`evict-lru`: 1,540).
- The store went over budget at 29 of 96 sleeps (4 of 7 users); 594 notes were demoted.
- Cost: decisions $1.29 for the harness and $0.98 for `evict-lru`.


## 2026-12-02: memory harness on LongMemEval, Qwen3.6-35B-A3B at `minimal` (dev)

What each part of the harness buys, measured against the no-harness baselines of #37 under
the same settings. Development only; the held-out 350 questions were run afterwards (entry of 2026-12-03).

### Setup

- **Model and settings as in #37:** `Qwen/Qwen3.6-35B-A3B`, `--effort minimal`, answer cap
  1,024 tokens, Sail `flex` tier. Notes are written by the same model at the same effort.
- **Budgets:** the answer prompt gets 2,000 tokens of memory (`--history-budget 2000`) and the
  note store holds 2,000 tokens (`--store-budget 2000`). The whole history is 115k to 130k
  ruler tokens, so the answer sees under 2% of it.
- **Questions:** dev split, 150 questions, set `160d15d13ba2`; 138 answerable, 12 abstention.
- **Judge:** `claude-opus-5-5`, medium effort, Claude Code subagents, as in #37.
- **Intervals** are 95% bootstrap. **Paired tests** are exact McNemar on the questions where
  two runs differ, written as gained / lost.
- **Baselines from #37 on the same questions:** `full` 0.720 [0.647, 0.787], `evidence`
  (ceiling) 0.827 [0.767, 0.887]. Their per-question grades are not in this checkout, so
  comparisons with them are unpaired.

### What each addition bought

Each row adds one thing to the row above it, except the two retrieval rows, which have no
notes and make no model calls.

| Condition | What it is | Accuracy |
|---|---|---|
| `memory-lru` | notes only; evicted notes are deleted | 0.400 [0.320, 0.480] |
| `memory-lru-archive` | evicted notes are demoted to an archive recall still searches; recall quotes the raw conversation behind the notes it shows | 0.600 [0.527, 0.680] |
| `memory-lru-archive-dense` | recall ranked by sentence embeddings instead of character overlap | 0.760 [0.687, 0.827] |
| `memory-lru-archive-dense-record` | quotes may come from anywhere in the raw record; notes get a quarter of the recall budget instead of half | **0.780 [0.713, 0.847]** |
| `retrieval-lexical` | most relevant passages of the whole history, character overlap | 0.440 [0.360, 0.520] |
| `retrieval-dense` | the same, sentence embeddings | 0.680 [0.607, 0.753] |

| Question type (n) | `memory-lru` | `-archive` | `-archive-dense` | `-archive-dense-record` | `retrieval-dense` | `full` (#37) | `evidence` (#37) |
|---|---|---|---|---|---|---|---|
| single-session-user (21) | 0.571 | 0.952 | 1.000 | 1.000 | 1.000 | 0.952 | 1.000 |
| single-session-assistant (17) | 0.294 | 0.529 | 0.882 | 0.941 | 0.882 | 1.000 | 1.000 |
| single-session-preference (9) | 0.556 | 0.333 | 0.667 | 0.778 | 0.778 | 0.667 | 0.778 |
| multi-session (40) | 0.175 | 0.375 | 0.700 | 0.700 | 0.475 | 0.525 | 0.700 |
| temporal-reasoning (40) | 0.350 | 0.600 | 0.600 | 0.600 | 0.450 | 0.600 | 0.775 |
| knowledge-update (23) | 0.739 | 0.826 | 0.870 | 0.913 | 0.957 | 0.870 | 0.870 |
| answerable (138) | 0.355 | 0.565 | 0.746 | 0.761 | 0.667 | 0.710 | 0.819 |
| abstention (12) | 0.917 | 1.000 | 0.917 | 1.000 | 0.833 | 0.833 | 0.917 |

- **The best harness, on under 2% of the history, scores 6 points above reading all of it**
  (0.780 against 0.720) and 5 below the evidence ceiling. The intervals overlap and the
  comparison is unpaired, so this is "at least as good", not "better".
- **Embedding recall is the largest single step:** best against `memory-lru-archive`, 33
  gained / 6 lost (p < 0.001).
- **Notes add to retrieval:** best against `retrieval-dense`, 18 / 3 (p = 0.0015). The gain
  is in multi-session (0.700 against 0.475) and temporal-reasoning (0.600 against 0.450).
- **Quoting from the whole record is not separable from quoting behind the shown notes:**
  7 / 4 (p = 0.55). It is kept because it makes recall independent of which notes exist.
- **A larger store did not help the lexical version:** `memory-lru-archive` with an 8,000
  token store scored 0.520 [0.440, 0.600].

### Where the best run loses

Loss trace for `memory-lru-archive-dense-record`, 138 answerable questions:

| Stage | Questions | Correct |
|---|---|---|
| evidence never noted | 4 | 2 |
| noted, not recalled | 6 | 3 |
| recalled | 128 | 100 |

- Every evidence turn was quoted for 87 questions, of which 72 were answered correctly.
- 28 questions were lost with the evidence recalled: the model had the material and still
  answered wrong. This is why the run sits near the `evidence` ceiling.
- 141 note-writing replies were unusable (see the note-writing section below).

### Two recall switches that did not help

| Condition | Accuracy | Against best |
|---|---|---|
| `…-record-widen`: the three best notes are added to the search query | 0.773 [0.707, 0.840] | 4 / 5 |
| `…-record-dated`: notes shown oldest first with their dates | 0.767 [0.700, 0.833] | 2 / 4 |
| `…-record-widen-dated` | 0.753 [0.680, 0.820] | 4 / 8 |

- Widening raised the questions with every evidence turn quoted from 87 to 99 and
  temporal-reasoning from 0.600 to 0.675, but lost as much elsewhere. Both switches stay in
  the code, off.

### Forgetting: deletion, policy, and an oracle

Same embeddings, no archive: an evicted note is gone.

| Condition | Accuracy | Evidence noted, then dropped (of 138) |
|---|---|---|
| `memory-oldest-dense` | 0.373 [0.300, 0.453] | 86 |
| `memory-lru-dense` | 0.387 [0.307, 0.467] | 72 |
| `memory-lru-dense-oracle`: never evicts a note written from an evidence turn | 0.640 [0.560, 0.713] | 0 |
| `memory-lru-archive-dense-record` (demote, quote the record) | 0.780 [0.713, 0.847] | 0 |

- **The policy does not matter here:** `oldest` against `lru`, 4 / 6 (p = 0.75).
- **Deleting costs about 25 points that a perfect policy would get back:** oracle against
  `lru`, 40 / 2 (p < 0.001).
- **Demotion beats the perfect policy:** best against oracle, 31 / 10 (p = 0.0015). With
  every needed note kept, notes alone still lose detail: 0.294 on single-session-assistant
  against 0.941 with quotes.
- **Better search does not rescue deleted notes:** `memory-lru-dense` against `memory-lru`,
  5 / 7 (p = 0.77).
- **Limit.** LongMemEval asks one question after the whole history, so nothing is recalled
  while the store fills. `lru` therefore orders by when a note was last written or updated, and policies that use recall
  counts cannot be told apart on this benchmark.

### 500-conversation histories (`--variant m`, first 30 dev questions)

Histories have a median of about 476 sessions and 1.2M ruler tokens, more than four times
Qwen's context. `full` keeps the newest 260,000 tokens. Set `779d9c00526f`: 29 answerable.

| Condition | Accuracy | Same 30 questions on `s` |
|---|---|---|
| `full`, newest 260,000 tokens | 0.167 [0.033, 0.300] | |
| `retrieval-dense`, 2,000 tokens | 0.600 [0.433, 0.767] | 0.733 |
| `memory-lru-archive-dense-record`, 2,000 / 2,000 | 0.633 [0.467, 0.800] | 0.800 |
| `…-record-widen` | 0.600 [0.433, 0.767] | |

- **Once the history no longer fits, both memory conditions beat the model's own context:**
  harness against `full`, 16 / 2 (p = 0.0013).
- **Harness and plain retrieval are tied at this size:** 4 / 3. Thirty questions cannot
  separate them.
- Loss trace: evidence recalled for 18 of 29 (12 correct), noted but not recalled for 6
  (1 correct), never noted for 5 (all 5 correct, from record quotes). The store held about
  29 notes of roughly 630 written per question. 694 note-writing replies were unusable.

### 500-conversation histories, all 150 dev questions

The same two conditions on every dev question (set `160d15d13ba2`), after the note-writing
fix below. Recall budget 2,000 tokens, store budget 2,000.

| Type (n) | `retrieval-dense` | `memory-lru-archive-dense-record` | Harness on `s` |
|---|---|---|---|
| single-session-user (21) | 0.762 | 0.905 | 1.000 |
| single-session-assistant (17) | 0.824 | 0.765 | 0.941 |
| single-session-preference (9) | 0.556 | 0.667 | 0.778 |
| multi-session (40) | 0.450 | 0.500 | 0.700 |
| temporal-reasoning (40) | 0.325 | 0.525 | 0.600 |
| knowledge-update (23) | 0.870 | 0.826 | 0.913 |
| overall (150) | 0.573 [0.493, 0.653] | 0.653 [0.573, 0.727] | 0.780 [0.713, 0.847] |

- **The harness beats plain retrieval at this size too:** 20 / 8 (p = 0.036). On `s` the
  same pair is 18 / 3 (p = 0.0015). Half of the gains (10 of 20) are temporal-reasoning.
- **Ten times the history costs both about the same:** retrieval drops 0.680 to 0.573, the
  harness 0.780 to 0.653.
- **Recall is now where the harness loses.** Evidence was recalled for 97 questions (70
  correct) and kept but not recalled for 41 (17 correct); on `s` those were 131 and 7. No
  question lost its evidence at note-writing or eviction. The store held a median of 28
  notes with 627 in the archive; 1 note-writing reply was unusable.
- Cost: about $26 for the harness run (most of it note-writing), cents for retrieval.

### Note-writing replies that could not be read

- **Cause.** 141 note-writing replies were unusable in the best run (about 1 per question)
  and 694 in the 30-question `m` run. Across every cached Qwen note-writing reply, 1,509 of
  39,436 failed to parse, in two ways:
  - 555 held real operations in a shape the parser refused: inside a copy of the schema
    with unbalanced braces, as a bare list, or as a single operation.
  - 954 only repeated the schema.
- **Fix.** The first kind is now read. A reply that is still unusable is asked for once
  more, with a sentence saying what was wrong.
- **Result, same condition rerun:** 0 unusable replies; evidence never noted falls from 4
  questions to 0; accuracy unchanged at 0.780 [0.713, 0.847] (2 gained / 2 lost).
- The fix closes a hole without moving the score, because quotes from the raw record were
  already covering most of what the missing notes would have held.

### Notes that work out relative dates: no gain

Wrong temporal-reasoning answers in the best run are mostly date arithmetic at answer time
("three weeks ago" in a note dated by its conversation), not missing evidence: 32 of 40 had
the evidence recalled and 19 were right. `…-record-resolve` asks the note writer to add the
date a relative mention works out to.

| Condition | Accuracy | temporal-reasoning | Against best |
|---|---|---|---|
| `memory-lru-archive-dense-record` (with the note-writing fix) | 0.780 [0.713, 0.847] | 0.600 | |
| `memory-lru-archive-dense-record-resolve` | 0.753 [0.687, 0.820] | 0.600 | 8 / 12 (p = 0.50) |

- Temporal-reasoning did not move (3 gained / 3 lost). Not adopted; the condition stays for
  the record.

### Searching again after seeing the first search: more evidence, no gain

Recall is one search with the question. `…-record-again` makes it a loop of two: the model is
shown what the question found and may write up to two more searches for what is missing (or
`NONE`); the question and each further search then take turns picking passages. The recall
keeps its 2,000 tokens; the cost is one more model call per question.

| Condition | Accuracy | multi-session | temporal-reasoning | Against best |
|---|---|---|---|---|
| `memory-lru-archive-dense-record` | 0.780 [0.713, 0.847] | 0.700 | 0.600 | |
| `memory-lru-archive-dense-record-again` | 0.747 [0.673, 0.813] | 0.600 | 0.550 | 3 / 8 (p = 0.23) |
| `memory-lru-archive-dense-record-again-keyword` | 0.760 [0.693, 0.827] | 0.600 | 0.625 | 5 / 8 (p = 0.58) |

`…-again-keyword` ranks the further searches by keyword match (BM25 over whole words)
instead of by embeddings; the question itself is still ranked by embeddings.

- The model asked for further searches on 78 of 150 questions and said nothing was missing
  on 72, in both runs.
- **Ranked by embeddings, the further searches found no more evidence:** on those 78
  questions the recall quoted 91 of 154 evidence turns, against 93 with the question alone.
  They only moved budget away from the passages the question itself ranked highest.
- **Ranked by keyword, they found more evidence, and accuracy still did not rise:** 114 of
  154 evidence turns quoted, and every evidence turn quoted for 55 of the 78 questions
  against 41. Accuracy on the 78 was 0.615 against 0.654. With the evidence in front of it,
  the model at `minimal` still gets the multi-session and temporal questions wrong: on `s`
  the limit is answering, not recall.
- One loss of the embeddings run is the grader, not the method: the answer was word for word
  the same as in the best run and was graded differently (1 of 87 identical answers; 0 of 89
  in the keyword run).
- **At effort `medium` the keyword loop changes nothing:** 0.807 [0.747, 0.867] against the
  harness's 0.813 at `medium`, 2 / 3. The model asked for further searches on 39 questions
  instead of 78, and they added little evidence (36 of 66 evidence turns quoted, against
  33). No identical answer was graded differently (0 of 112).
- **On the 500-conversation histories the keyword loop is ahead, not significantly:** 0.680
  [0.607, 0.753] against the harness's 0.653, paired 12 gained / 8 lost (p = 0.50);
  multi-session 0.625 against 0.500, temporal-reasoning 0.525 both, single-session-preference
  0.444 against 0.667 (n = 9). The model asked for further searches on 99 of 150 questions.
  On those the recall quoted 114 of 190 evidence turns against 79, and every evidence turn
  for 47 of 92 questions against 30; accuracy on the 99 was 0.596 against 0.556. No
  identical answer was graded differently (0 of 59). One run; 150 questions cannot tell a
  gain of this size from none.
- Neither is adopted; the conditions stay for the record. The keyword loop reliably finds
  more evidence at both history sizes; whether that turns into accuracy on long histories
  needs more questions than the dev split has. Not tried with a stronger model, where others
  report that search loops pay off.

### The same harness at effort `medium`

One run of `memory-lru-archive-dense-record` (with the note-writing fix) at `--effort medium`,
notes written at `medium` too, other settings unchanged. Baselines are #37's `medium` runs.

| Qwen3.6-35B-A3B, dev 150 | `minimal` | `medium` |
|---|---|---|
| `full` (#37) | 0.720 [0.647, 0.787] | 0.773 [0.700, 0.840] |
| `memory-lru-archive-dense-record`, 2,000 / 2,000 | 0.780 [0.713, 0.847] | 0.813 [0.747, 0.873] |
| `evidence`, ceiling (#37) | 0.827 [0.767, 0.887] | 0.873 [0.813, 0.927] |

| Question type (n) | harness `medium` | `full` `medium` (#37) |
|---|---|---|
| single-session-user (21) | 1.000 | 1.000 |
| single-session-assistant (17) | 0.941 | 1.000 |
| single-session-preference (9) | 0.667 | 0.556 |
| multi-session (40) | 0.750 | 0.675 |
| temporal-reasoning (40) | 0.775 | 0.700 |
| knowledge-update (23) | 0.783 | 0.783 |
| answerable (138) | 0.812 | 0.761 |
| abstention (12) | 0.833 | 0.917 |

- **The picture holds at `medium`:** the harness sits between `full` and the ceiling, 4
  points above `full` and 6 below the ceiling, with overlapping intervals (unpaired).
- **Reasoning, not recall, moved temporal-reasoning:** 0.600 at `minimal` to 0.775 at
  `medium` with the same recall. Harness `medium` against harness `minimal` overall: 12
  gained / 7 lost (p = 0.36).
- Loss trace at `medium`: evidence recalled for 128 of 138 (107 correct), kept but not
  recalled for 8 (3), never noted for 2 (2).

### The same harness on GLM-5.3 (#46)

Run by Ty on GLM-5.3 at `minimal`, dev 150, same settings and judge; `full` and `evidence` are
the #37 baselines. The harness row is the run at `0ae7a3e` (with the note-writing fix); the
other rows were run at `d13e908`.

| Condition | Accuracy | multi-session | temporal-reasoning | knowledge-update |
|---|---|---|---|---|
| `memory-lru-archive` | 0.633 [0.560, 0.713] | 0.375 | 0.725 | 0.826 |
| `retrieval-dense` | 0.780 [0.713, 0.847] | 0.625 | 0.675 | 0.913 |
| `memory-lru-archive-dense-record` | 0.813 [0.747, 0.873] | 0.750 | 0.650 | 0.870 |
| `full` | 0.867 [0.813, 0.920] | 0.775 | 0.875 | 0.826 |
| `evidence` | 0.920 [0.873, 0.960] | 0.875 | 0.900 | 0.913 |

- **The gain over the earlier harness carries over:** at `d13e908`, 38 gained / 9 lost against
  `memory-lru-archive` (p < 0.001), 19 points against 18 on Qwen.
- **On GLM the harness is not above reading the whole history:** against `full`, 10 / 18
  (p = 0.19). GLM's `full` is 5 points under its ceiling, so there is little room.
- **Harness against plain retrieval is not established on GLM:** 14 / 9 (p = 0.41), against
  18 / 3 on Qwen.
- **On the 500-conversation histories GLM's own context fails:** `full` on the 30-question
  set with the newest 1,046,000 tokens scored 0.433 [0.267, 0.600], against 0.867 on `s` for
  the same questions. No GLM harness run on `m` is recorded yet.

### Cost

Qwen bills about $0.06 per million tokens. The runs of 2026-12-01 and 2026-12-02 in this
entry, without the two older `memory-lru` and `memory-lru-archive` runs: about $18, of which
the `medium` run is roughly $8.

## 2026-11-30: No-harness baselines, Kimi-K3.1-Pro and DeepSeek-V4.1-Flash, at three reasoning efforts (#38)

### Setup

- **Models, on Sail Research's OpenAI-compatible endpoint, default (ASAP) tier, chat completions.**
  - `moonshotai/Kimi-K3.1-Pro`: context 1,048,576. `deepseek-ai/DeepSeek-V4.1-Flash-1017`:
    context 1,048,576. List prices per million tokens: $1.50 / $10.00 and $0.09 / $0.30.
- **Three efforts, sent explicitly: `minimal`, `medium`, `max`** (Sail's top level). Temperature 0.
- **No output limit.** Each request asked for the most Sail allows (DeepSeek 384,000 tokens; Kimi
  whatever is left of its context). Every one of the 14,664 calls ended normally. They were made
  with `scripts/sail_effort_runs.py`, which calls the repo's own run functions through a client that
  overrides the effort and the output limit, so the 1,024 and 4,096 caps (and #42's reasoning room)
  do not apply. The runs were made from commit `5ba2b6a` with the script before it was tidied for the
  repo (formatting, the spend stop from an environment variable, dev split only). Where a cap would have cut a reply is noted below. The first pilot (36 requests)
  supplied 3 evidence answers and 3 decisions per model and effort, with identical settings.
- **Prompts:** the repo's own answer, decision and judge prompts, unchanged (`evidence` variant
  for ProAgentBench). Nothing here is the benchmarks' own prompts.
- **LongMemEval:** dev split, 150 questions, set `160d15d13ba2`; history budget 1,046,576, so no
  session was dropped (the longest history is 128,392 ruler tokens).
- **ProAgentBench:** condition `none`, eval subset `2082d12d8b8f`, 1,994 decisions (997 positive).
  Intent is not scored: `data/samples/intent_labels.jsonl` was not available.
- **Judge (LongMemEval):** `claude-opus-5-5` at medium effort, as Claude Code subagents, through
  `longmemeval.judge_external`, unmodified: its prompts, system prompt, verdict rule and bootstrap.
  50 prompts per subagent, run names hidden from it. Each reply is a sentence or two of reasoning
  and then the verdict line (the system prompt allows that; the instruction asked for it).

### LongMemEval, dev split (150 questions)

Accuracy, with 95% bootstrap intervals:

| Model | Effort | `none` | `full` | `evidence` (ceiling) |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | minimal | 0.080 [0.040, 0.127] | 0.760 [0.687, 0.827] | 0.873 [0.813, 0.920] |
| DeepSeek-V4.1-Flash | medium | 0.080 [0.040, 0.127] | 0.913 [0.867, 0.953] | 0.907 [0.853, 0.947] |
| DeepSeek-V4.1-Flash | max | 0.080 [0.040, 0.127] | 0.913 [0.860, 0.953] | 0.913 [0.867, 0.953] |
| Kimi-K3.1-Pro | minimal | 0.080 [0.040, 0.127] | 0.933 [0.893, 0.967] | 0.947 [0.907, 0.980] |
| Kimi-K3.1-Pro | medium | 0.080 [0.040, 0.127] | 0.913 [0.867, 0.953] | 0.947 [0.907, 0.980] |
| Kimi-K3.1-Pro | max | 0.080 [0.040, 0.127] | 0.953 [0.920, 0.987] | 0.967 [0.933, 0.993] |

`full` by question type, minimal / medium / max:

| Question type (n) | DeepSeek | Kimi |
|---|---|---|
| single-session-user (21) | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| single-session-assistant (17) | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| single-session-preference (9) | 0.667 / 0.889 / 0.889 | 0.889 / 0.889 / 0.889 |
| multi-session (40) | 0.700 / 0.850 / 0.875 | 0.875 / 0.875 / 0.925 |
| temporal-reasoning (40) | 0.575 / 0.850 / 0.900 | 0.950 / 0.900 / 0.950 |
| knowledge-update (23) | 0.826 / 1.000 / 0.870 | 0.913 / 0.870 / 0.957 |
| answerable (138) | 0.761 / 0.913 / 0.913 | 0.935 / 0.913 / 0.957 |
| abstention (12) | 0.750 / 0.917 / 0.917 | 0.917 / 0.917 / 0.917 |

- **`none` works as a floor:** all six runs answered 0 of 138 answerable questions and abstained
  correctly on all 12.
- **Reasoning matters for DeepSeek on the full history.** At `minimal` (no reasoning tokens at
  all) it scores 0.760; `medium` scores 0.913 (25 questions gained, 2 lost; exact paired test
  p < 0.001). `medium` and `max` do not differ (4 gained, 4 lost). On `evidence` the efforts do
  not differ (p ≥ 0.23).
- **Kimi's `minimal` and `medium` are one level in practice:** median 106 and 107 reasoning tokens
  per call, mean output 197 in both, and no difference in score (142 of 150 on `evidence`
  in both; 140 vs 137 on `full`). `max` is higher on `full` (6 questions more than `medium`, none
  lost, p = 0.03) and on `evidence` (3 more, none lost, p = 0.25). At `max`, 32 of 450 LongMemEval
  answers ran past 1,024 output tokens, so a 1,024 cap would have cut them.
- **Kimi leads DeepSeek** on `evidence` at `minimal` (13 vs 2 questions, p = 0.007) and `max`
  (9 vs 1, p = 0.02), and on `full` at `minimal` (26 vs 0). Elsewhere the gaps are within noise.
  These are 12 unadjusted paired tests; 95% intervals at n = 150 are ±4 to ±7 points.

### ProAgentBench, `none`

| Model | Effort | Accuracy | F1 | AUROC | False alarm |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | minimal | 0.576 | 0.560 | 0.619 | 0.386 |
| DeepSeek-V4.1-Flash | medium | 0.571 | 0.541 | 0.603 | 0.365 |
| DeepSeek-V4.1-Flash | max | 0.583 | 0.572 | 0.609 | 0.391 |
| Kimi-K3.1-Pro | minimal | 0.603 | 0.614 | 0.628 | 0.427 |
| Kimi-K3.1-Pro | medium | 0.603 | 0.613 | 0.628 | 0.423 |
| Kimi-K3.1-Pro | max | 0.604 | 0.614 | 0.631 | 0.423 |

- No parse failures in any run. Effort does not change either model's accuracy (paired p ≥ 0.16).
- Kimi is more accurate than DeepSeek at every effort (p = 0.015, 0.002, 0.033 at `minimal`,
  `medium`, `max`), by 2 to 3 points, with a higher false-alarm rate.
- At `max`, 13 DeepSeek and 5 Kimi replies ran past 4,096 output tokens, the decision cap, so a
  capped run would have cut them. These runs send the effort explicitly; `harness.run`'s decision
  step passes effort `low`, so memory-harness runs on `main` are at a different level from these.

### Tokens, cost and checks

| Run (LongMemEval `full`) | DeepSeek | Kimi |
|---|---|---|
| Input tokens, per effort | 15.7M | 15.5M |
| Output tokens, minimal / medium / max | 8k / 35k / 46k | 24k / 24k / 72k |

- **Cost:** $121.00 for these runs (about $115.0 Kimi, $6.0 DeepSeek).
- **Judge checks:** 2,700 verdicts, none unusable. 300 were graded twice by independent
  subagents and all agreed. Every subagent was `claude-opus-5-5` at medium effort, saw its whole
  batch, and opened no other run's files, answers or keys.
- **Judging was redone once.** The first pass used a trimmed version of the judge prompt (no
  system prompt, no final yes/no line, up to 108 answers per subagent). The table above is the
  second pass, with the unmodified prompt. 3 of 2,700 verdicts changed, all from yes to no.
- **Comparing with the GLM and Qwen runs (#37):** same questions, answer prompt, judge, judge
  prompt and verdict rule. Those runs are at `minimal` with a 1,024 cap, so compare their rows with
  `minimal` here. No `minimal` answer here exceeded 1,024 tokens, so the cap makes no difference.
- **Not in these tables:** earlier runs at the 1,024 cap and Sail's default efforts, re-asks of
  their cut-off answers, and ProAgentBench `recency` (a memory baseline). The held-out 350 was run
  earlier in that form and is left out here, as #38 asks.

## 2026-11-30: LongMemEval no-harness baselines, GLM-5.3 and Qwen3.6-35B-A3B (#37)

### Setup

- **Models, on Sail Research's OpenAI-compatible endpoint.**
  - `zai-org/GLM-5.3`: context 1,048,576. Its reasoning cannot be turned off. Run on the
    `balanced` tier as chat completions.
  - `Qwen/Qwen3.6-35B-A3B`: context 262,144. Sail serves it only on the `flex` tier, which
    takes only background requests, so it runs as background responses that are polled
    (`HARNESS_OPENAI_SERVICE_TIER=flex`).
- **Reasoning effort `minimal` for both** (`--effort minimal`). The answer cap stays at 1,024
  tokens and the temperature at 0. Reasoning comes back in a separate field, so none of it
  appears in the answers. Memory-harness runs that are compared with these must use the
  same effort.
- **`full` is the whole history for every question.**
  - `--history-budget` was 1,046,000 for GLM and 260,000 for Qwen. Both are above the longest
    history: 128,392 ruler tokens on dev and 130,163 on test.
  - Server-counted prompts have a median of 105k tokens (GLM) and 109k (Qwen). So the ruler
    counts about 18% more tokens than GLM's tokenizer and 14% more than Qwen's. No prompt
    was rejected as too long.
- **Judge: `claude-opus-5-5` at medium effort, run as Claude Code subagents** through
  `longmemeval.judge_external`.
  - The judge prompts, system prompt, yes/no verdict rule and bootstrap scoring are the ones
    in `longmemeval.judge`, unchanged.
  - Each subagent gets a batch of 50 prompts and grades each prompt on its own.
  - Because the judge differs, these scores are not comparable with runs judged by
    `longmemeval.judge`'s default (Sonnet 5.5).
  - **Audit.** A second grader re-graded 121 verdicts blind and agreed on 120. The sample was
    30 yes and 30 no verdicts drawn at random, every cut-off answer, and every abstention
    judged yes in `full`.
    - The one judge error was too strict: held-out Qwen `evidence` `e4e14d04`, worth 0.3
      points, left as judged.
    - The judge grades a response by the answer it settles on. Qwen often opens with a wrong
      value and corrects itself, and those count as correct: about 3–10 points of Qwen's
      scores, depending on the run. GLM almost never does this. A grader that scored the
      first answer given would lower Qwen relative to GLM.

### Dev split (150 questions, set `160d15d13ba2`)

Accuracy, with 95% bootstrap intervals:

| Model | `none` | `full` | `evidence` (ceiling) | `full` minus ceiling |
|---|---|---|---|---|
| GLM-5.3 | 0.093 [0.047, 0.140] | 0.867 [0.813, 0.920] | 0.920 [0.873, 0.960] | -0.053 |
| Qwen3.6-35B-A3B | 0.080 [0.040, 0.127] | 0.720 [0.647, 0.787] | 0.827 [0.767, 0.887] | -0.107 |

| Question type (n) | GLM `full` | GLM `evidence` | Qwen `full` | Qwen `evidence` |
|---|---|---|---|---|
| single-session-user (21) | 1.000 | 1.000 | 0.952 | 1.000 |
| single-session-assistant (17) | 1.000 | 1.000 | 1.000 | 1.000 |
| single-session-preference (9) | 0.778 | 0.889 | 0.667 | 0.778 |
| multi-session (40) | 0.775 | 0.875 | 0.525 | 0.700 |
| temporal-reasoning (40) | 0.875 | 0.900 | 0.600 | 0.775 |
| knowledge-update (23) | 0.826 | 0.913 | 0.870 | 0.870 |
| answerable (138) | 0.862 | 0.928 | 0.710 | 0.819 |
| abstention (12) | 0.917 | 0.833 | 0.833 | 0.917 |

- **`none` works as a floor.**
  - Qwen answered 0 of 138 answerable questions and correctly abstained on all 12
    abstention questions.
  - GLM answered 2 of 138. In both it said it had no record, then answered from general
    knowledge, which the judge's "contains the answer" rule accepts.
- **GLM reads a whole 105k-token history almost as well as the evidence sessions alone.**
  That leaves a memory harness about 5 points of room on GLM. The largest per-type gaps are
  preference (11 points, n=9), multi-session (10) and knowledge-update (9).
- **Qwen loses 11 points to the long context**, mostly in multi-session and
  temporal-reasoning (17.5 points each). That is where a harness has the most room.
- **Cut-offs and refusals.** 1 of 900 answers was cut off at 1,024 tokens (Qwen,
  `evidence`, multi-session). There were no refusals and no unusable judge replies.
- **Tokens per run**, from `answers.jsonl`, input / output:

  | Run | GLM-5.3 | Qwen3.6-35B-A3B |
  |---|---|---|
  | `full` | 15.7M / 15k | 16.3M / 14k |
  | `evidence` | 0.88M / 12k | 0.91M / 16k |
  | `none` | 19k / 7k | 21k / 2k |

  At Sail's list prices, the two dev `full` runs were billed about $7.50 (GLM, $0.50 per
  million input tokens) and $0.80 (Qwen, $0.05). The table counts 8 answers per model that
  came from the smoke test's cache.

### More reasoning: effort `medium` and `max`, dev split

The same three conditions, rerun at reasoning effort `medium` and `max`. The changes from the
`minimal` runs:
- **Tier and transport.** Both models ran on Sail's `flex` tier as polled background
  responses. Long reasoning on a synchronous request could outlast the client's 10-minute
  read timeout.
- **Output cap.** 131,072 tokens in total, reasoning included. That is well above any
  finished answer and still fits Qwen's 262k window.
  - Since #42, `--max-tokens` on main is the room for the visible answer, and reasoning room is
    added on top by effort. The same total is `--max-tokens 106496` at `medium` and
    `--max-tokens 65536` at `max`.
  - Main's default room (25,600 tokens at `medium`, 66,560 at `max`) would have cut off only
    the 4 runaways listed below, out of 6,000 answers.
- **Everything else** is unchanged: prompts, budgets, temperature 0, and the judge (Opus 5.5 at
  medium effort, 50 prompts per subagent).

| Model | Effort | `none` | `full` | `evidence` | `full` minus ceiling |
|---|---|---|---|---|---|
| GLM-5.3 | minimal | 0.093 [0.047, 0.140] | 0.867 [0.813, 0.920] | 0.920 [0.873, 0.960] | -0.053 |
| GLM-5.3 | medium | 0.080 [0.040, 0.127] | 0.887 [0.833, 0.933] | 0.907 [0.853, 0.953] | -0.020 |
| GLM-5.3 | max | 0.080 [0.040, 0.127] | 0.920 [0.873, 0.960] | 0.920 [0.880, 0.960] | 0.000 |
| Qwen3.6-35B-A3B | minimal | 0.080 [0.040, 0.127] | 0.720 [0.647, 0.787] | 0.827 [0.767, 0.887] | -0.107 |
| Qwen3.6-35B-A3B | medium | 0.080 [0.040, 0.127] | 0.773 [0.700, 0.840] | 0.873 [0.813, 0.927] | -0.100 |
| Qwen3.6-35B-A3B | max | 0.080 [0.040, 0.127] | 0.813 [0.753, 0.873] | 0.873 [0.820, 0.927] | -0.060 |

| `full` by type (n) | GLM minimal | GLM medium | GLM max | Qwen minimal | Qwen medium | Qwen max |
|---|---|---|---|---|---|---|
| single-session-user (21) | 1.000 | 1.000 | 1.000 | 0.952 | 1.000 | 1.000 |
| single-session-assistant (17) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-session-preference (9) | 0.778 | 0.778 | 0.889 | 0.667 | 0.556 | 0.667 |
| multi-session (40) | 0.775 | 0.825 | 0.875 | 0.525 | 0.675 | 0.725 |
| temporal-reasoning (40) | 0.875 | 0.875 | 0.950 | 0.600 | 0.700 | 0.750 |
| knowledge-update (23) | 0.826 | 0.870 | 0.826 | 0.870 | 0.783 | 0.826 |
| answerable (138) | 0.862 | 0.884 | 0.920 | 0.710 | 0.761 | 0.797 |
| abstention (12) | 0.917 | 0.917 | 0.917 | 0.833 | 0.917 | 1.000 |

- **Reasoning closes all of GLM's long-context gap and part of Qwen's.**
  - GLM at `max` loses nothing to the whole 105k-token history: `full` equals its `evidence`
    ceiling.
  - Qwen's gap shrinks from 11 points to 6, so a bit under half of it closes. Its `full` score
    rises 0.720 → 0.773 → 0.813, mostly from multi-session (0.53 → 0.73) and
    temporal-reasoning (0.60 → 0.75).
  - So the room a memory harness has depends heavily on the effort it is compared at.
    Harness runs must use the same effort as the baseline they are compared with.
- **Effort barely moves the floor; it lifts Qwen's ceiling.**
  - `none` stays at 0.08–0.09.
  - Qwen's `evidence` ceiling rises from 0.827 to 0.873, about 5 points. GLM's stays at
    0.91–0.92.
- **How much each model reasons.** Median output tokens on `full`, reasoning included:
  - GLM: 112 at `medium`, 318 at `max`.
  - Qwen: about 1,230–1,290 at both, so `max` does not make it reason longer.
  - Only 20 of Qwen's 150 answers are identical between `medium` and `max`. No same-effort
    rerun was made, though, so sampling noise and effort cannot be told apart.
- **One runaway, and no other cap problems.**
  - One GLM `max` `full` answer (knowledge-update) reasoned through the whole 131,072-token
    cap and returned nothing. It is counted as cut off and judged as returned, like every
    other cut-off.
  - We asked that one question again on `flex` with a 917,504-token cap. GLM answered in
    1,169 tokens and 22 seconds. So for this question the cause was a loop, not a cap that
    was too low. The probe's answer was not judged.
  - No other dev answer came near the cap: the largest was 35,692 tokens, and the 95th
    percentile per run was at most 3.2k.

### Held-out split (350 questions, set `4bdebd0c6aa9`): baselines only

- **These runs went against a request.** The owner had asked (on #37) that the 350 not be run
  for these baselines yet. They were run anyway, at the assignee's decision, and are
  disclosed here.
- **How they were run.** They used `--split test --final` and are stored apart from the dev
  runs, under `runs/heldout-test350/`.
- **Nothing was tuned on them.** The settings (effort, answer cap, budgets, judge) were fixed
  after an 8-question smoke test, before any dev result existed, and were not changed after
  any result was seen. Each held-out question was answered once per condition and model at
  `minimal`. It was answered again at `medium` and `max` (below), so three times in all.
- **The split is still unused for any harness method.**

| Model | `none` | `full` | `evidence` (ceiling) | `full` minus ceiling |
|---|---|---|---|---|
| GLM-5.3 | 0.069 [0.043, 0.094] | 0.891 [0.860, 0.926] | 0.949 [0.923, 0.971] | -0.057 |
| Qwen3.6-35B-A3B | 0.051 [0.029, 0.074] | 0.709 [0.660, 0.754] | 0.840 [0.800, 0.877] | -0.131 |

| Question type (n) | GLM `full` | GLM `evidence` | Qwen `full` | Qwen `evidence` |
|---|---|---|---|---|
| single-session-user (49) | 1.000 | 1.000 | 0.857 | 0.980 |
| single-session-assistant (39) | 1.000 | 1.000 | 1.000 | 1.000 |
| single-session-preference (21) | 0.810 | 0.905 | 0.381 | 0.810 |
| multi-session (93) | 0.828 | 0.914 | 0.613 | 0.710 |
| temporal-reasoning (93) | 0.871 | 0.968 | 0.720 | 0.806 |
| knowledge-update (55) | 0.891 | 0.909 | 0.636 | 0.891 |
| answerable (332) | 0.892 | 0.949 | 0.705 | 0.840 |
| abstention (18) | 0.889 | 0.944 | 0.778 | 0.833 |

- **The held-out results agree with dev.**
  - Every held-out overall `full` and `evidence` score is inside the dev run's 95% interval.
    Per type, two fall outside it: Qwen `full` knowledge-update and Qwen `evidence`
    single-session-user.
  - `full` minus ceiling is -0.057 for GLM (dev: -0.053) and -0.131 for Qwen (dev: -0.107).
- **Qwen's long-context losses show up in more types on held-out.** With the whole history it
  loses preference -0.43 (n=21), knowledge-update -0.25, single-session-user -0.12,
  multi-session -0.10 and temporal-reasoning -0.09. GLM's largest losses are 9 to 10 points
  each, on temporal-reasoning, preference and multi-session.
- **Cut-offs.**
  - Qwen: 5 answers in `evidence` and 4 in `full` reached the 1,024-token cap while writing
    out long lists or step-by-step working.
  - GLM: 1 answer in `full` (a temporal question) used all 1,024 tokens on reasoning even at
    `minimal` and returned an empty answer.
  - Cut-off answers are judged as returned. All 6 cut off in `evidence` (dev and held-out)
    were judged wrong, which lowers Qwen's ceiling slightly. 3 of the 4 Qwen cut-offs in
    `full` were judged correct.
  - There were no refusals and no unusable judge replies.
- **Tokens and cost.**
  - `full` used 36.8M input tokens (GLM) and 38.1M (Qwen); `evidence` used 2.0M and 2.1M.
  - Over every harness call in this entry (smoke tests, dev and held-out; 1,500 billed calls
    per model), GLM used 55.5M input and 116k output tokens, about $28 at list price. Qwen
    used 57.5M and 119k, about $3. About ten manual probe calls to the endpoint during setup
    are not logged.

### More reasoning: effort `medium` and `max`, held-out split

- **These runs also went against the owner's request.** Like the `minimal` held-out runs, they
  were run at the assignee's decision, despite the request on #37 to hold the 350 back.
- **The held-out set has now been answered three times** per condition and model, and the
  decision to run `medium` and `max` came after the `minimal` held-out results were known.
  Nothing was tuned on it, and the settings are the dev runs' settings. Still, treat it as
  used for baselines, and keep it untouched for any harness method.
- **How they were run.** The same settings as the dev runs at `medium` and `max`, with
  `--split test --final`. They are stored under `runs/heldout-test350/` with `-medium` and
  `-max` in the run names. They started after the dev runs at these efforts had finished, and
  no setting changed between the two.

| Model | Effort | `none` | `full` | `evidence` | `full` minus ceiling |
|---|---|---|---|---|---|
| GLM-5.3 | minimal | 0.069 [0.043, 0.094] | 0.891 [0.860, 0.926] | 0.949 [0.923, 0.971] | -0.057 |
| GLM-5.3 | medium | 0.071 [0.046, 0.097] | 0.906 [0.874, 0.934] | 0.946 [0.920, 0.969] | -0.040 |
| GLM-5.3 | max | 0.057 [0.034, 0.083] | 0.940 [0.911, 0.963] | 0.954 [0.931, 0.974] | -0.014 |
| Qwen3.6-35B-A3B | minimal | 0.051 [0.029, 0.074] | 0.709 [0.660, 0.754] | 0.840 [0.800, 0.877] | -0.131 |
| Qwen3.6-35B-A3B | medium | 0.051 [0.029, 0.074] | 0.806 [0.763, 0.846] | 0.897 [0.866, 0.929] | -0.091 |
| Qwen3.6-35B-A3B | max | 0.051 [0.029, 0.074] | 0.797 [0.754, 0.837] | 0.889 [0.854, 0.920] | -0.091 |

| `full` by type (n) | GLM minimal | GLM medium | GLM max | Qwen minimal | Qwen medium | Qwen max |
|---|---|---|---|---|---|---|
| single-session-user (49) | 1.000 | 1.000 | 0.980 | 0.857 | 0.980 | 0.980 |
| single-session-assistant (39) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 |
| single-session-preference (21) | 0.810 | 0.857 | 0.952 | 0.381 | 0.381 | 0.381 |
| multi-session (93) | 0.828 | 0.860 | 0.882 | 0.613 | 0.677 | 0.699 |
| temporal-reasoning (93) | 0.871 | 0.892 | 0.957 | 0.720 | 0.817 | 0.828 |
| knowledge-update (55) | 0.891 | 0.873 | 0.927 | 0.636 | 0.873 | 0.782 |
| answerable (332) | 0.892 | 0.907 | 0.943 | 0.705 | 0.798 | 0.792 |
| abstention (18) | 0.889 | 0.889 | 0.889 | 0.778 | 0.944 | 0.889 |

- **Held-out agrees with dev.** All eight overall `full` and `evidence` scores at `medium` and
  `max` fall inside the dev run's 95% interval.
- **GLM: more reasoning keeps closing the gap.** `full` rises 0.891 → 0.906 → 0.940, and its
  distance from the ceiling shrinks from 5.7 points to 4.0 and then 1.4. At `max`, GLM loses
  almost nothing to the whole history.
- **Qwen: `medium` captures the gain, and `max` adds nothing.**
  - `full` rises 0.709 → 0.806 at `medium`, then reads 0.797 at `max`. The gap to the ceiling
    is 9.1 points at both.
  - On dev, `max` was 4 points above `medium` (0.813 against 0.773). That did not replicate,
    so the dev gain was within noise.
  - This fits how long Qwen reasons: a median of about 1.3k output tokens on `full` at both
    efforts.
- **Qwen's preference score stays at 0.381 at every effort** (n=21), but its ceiling moves.
  - Its `evidence` preference score falls with more reasoning: 0.810 → 0.476 → 0.524 on
    held-out, and 0.778 → 0.556 → 0.556 on dev.
  - So at `medium` and `max`, Qwen's preference gap to the ceiling is only 10–14 points.
  - More reasoning makes it worse at applying preferences even from the evidence sessions
    alone.
- **Cut-offs.**
  - All are GLM runaways that reasoned through the whole 131,072-token cap and returned
    nothing: 2 in held-out `full` at `medium` (temporal-reasoning) and 1 in held-out `full` at
    `max` (knowledge-update). With the dev one at `max`, that is 4 of 6,000 answers.
  - Qwen had none at either effort. There were no refusals and no unusable judge replies.
- **Tokens and cost of the `medium` and `max` runs**, dev and held-out together. These are
  billed calls; the 8-question smoke tests are included.

  | Model | Billed calls | Input tokens | Output tokens | Approx. cost (flex list price) |
  |---|---|---|---|---|
  | GLM-5.3 | 3,000 | 111.0M | 1.52M | $47 |
  | Qwen3.6-35B-A3B | 3,000 | 115.1M | 3.31M | $7 |

  The single-question probe with a 917,504-token cap was logged separately, under
  `runs/probe-2133c1b5/`.


## 2026-11-30: held-out questions, and the concurrent-sleep run as launched

- **LongMemEval split, fixed before any baseline run.** `dev`: 150 questions, every type in
  proportion (set `160d15d13ba2`). `test`: the other 350 (set `4bdebd0c6aa9`), run once per
  method after the method is fixed; `longmemeval.run` refuses them without `--final`.
- **ProAgentBench has no clean held-out set among the 7 main users**: all of them were used
  in the 2026-11-28 and 2026-11-29 analyses. The 10 users outside the main set have never
  been run and are the held-out set from here on.
- **Concurrent sleep, as planned on 2026-11-28, narrowed to LRU** (the scored policy did not
  beat it): `evict-lru-concurrent-overwrite`, `-validate`, `-invalidate` at 400 / 150 with
  `--sleep-interval 60` and a 30-minute sleep, against `evict-lru` with the same interval
  and an instant sleep. Readings: the coherence counters, and accuracy and AUROC of each
  protocol against the instant-sleep reference.

## 2026-11-29: trigger memories and the always-on stream

Both follow-ups planned on 2026-11-28 (entry below), 400 / 150, one run per condition. Cost of
the five runs: $12.70 (decisions $10.72, extraction $1.20, sleep rewrite $0.65, importance
scoring $0.13). No memory failures.

### Trigger memories made things worse

| Condition | Acc | False alarm | AUROC | Fresh acc | Fresh AUROC | Sleeps over budget | Memories cut |
|---|---|---|---|---|---|---|---|
| `selfedit` | 0.587 | 0.399 | 0.632 | 0.608 | 0.573 | 42 of 96 | 125 |
| `selfedit-trigger` | 0.568 | 0.325 | 0.606 | 0.600 | 0.494 | 36 of 96 | 67 |
| `evict-oldest` | 0.603 | 0.322 | 0.635 | 0.651 | 0.549 | 64 of 96 | 662 |
| `evict-oldest-trigger` | 0.568 | 0.298 | 0.595 | 0.611 | 0.480 | 55 of 96 | 192 |

Paired, trigger minus habit version (bold = CI excludes zero):

| Store | AUROC, all | AUROC, fresh | Accuracy, all | Said yes, all |
|---|---|---|---|---|
| `selfedit` | **-0.025 [-0.048, -0.003]** | **-0.079 [-0.123, -0.034]** | -0.019 [-0.044, +0.005] | **-0.093 [-0.114, -0.070]** |
| `evict-oldest` | **-0.040 [-0.061, -0.018]** | **-0.069 [-0.112, -0.025]** | **-0.035 [-0.059, -0.012]** | **-0.059 [-0.081, -0.035]** |

`selfedit-trigger` minus `none`: fresh AUROC +0.013 [-0.022, +0.051], accuracy
**-0.034 [-0.058, -0.012]**. The fresh-decision gain of the habit memories is gone.

- **The test is confounded, as warned in the plan.** Trigger memories are long: the median
  decision received 1 line of memory (fresh) against 3 for `selfedit`, at the same 150
  tokens. Decisions sharing their exact memory text with an opposite-label decision rose
  from 199 to 484 of 733 fresh, and from 568 to 954 of 1,261 in-window.
- So this run shows that one long trigger sentence is worse than three short habits. It does
  not show whether trigger content helps at equal coverage. That needs short trigger
  memories or a larger recall budget.
- Trigger memories lower the yes-rate on every slice.

### Always-on stream

10,965 decisions over 50 user-days, 1,949 onsets (base rate 0.178), fingerprint
`b61ad42e5a30`. 10-minute cooldown, alerts may lead the onset by 2 minutes, thresholds fit
on the other users.

| Condition | Average precision | AUROC | Precision / recall at 5 per day | At 10 per day |
|---|---|---|---|---|
| `none` | 0.266 | 0.690 | 0.732 / 0.209 | 0.630 / 0.332 |
| `evict-lru` | 0.288 | 0.707 | 0.696 / 0.195 | 0.638 / 0.338 |
| `evict-scored` | 0.272 | 0.679 | 0.650 / 0.190 | 0.593 / 0.308 |

Paired bootstrap over user-days (1,000 resamples, a one-off script, not yet in
`evaluation`):

| Comparison | Average precision | AUROC |
|---|---|---|
| `evict-scored` minus `evict-lru` (primary) | -0.017 [-0.040, +0.016] | **-0.028 [-0.049, -0.009]** |
| `evict-lru` minus `none` | +0.023 [-0.012, +0.061] | +0.017 [-0.011, +0.040] |
| `evict-scored` minus `none` | +0.006 [-0.027, +0.036] | -0.012 [-0.043, +0.014] |

- **Primary reading is null, and the scored policy is behind LRU on AUROC.** With dense
  recalls the recall-frequency signal still does not help.
- **Neither store beats `none` on the stream.**
- **The cooldown caps the scale.** At 20 and 40 alerts per day every condition gives the same
  697 alerts (13.94 per day, precision 0.548, recall 0.378): with a 10-minute cooldown the
  agent cannot speak more often, so those two budgets measure the cooldown, not the
  condition. Speaking at every chance already has precision 0.548, so the conditions add
  about 0.08 to 0.18 precision over that at 5 to 10 alerts per day.
- Precision and recall at a budget have no intervals yet.

## 2026-11-28: eviction policies at 400 / 150 on the main set

First runs on the final decision set (fingerprint `2082d12d8b8f`, 1,994 decisions, 7 users),
store 400 / recall 150, Haiku 5.5 decisions, prompt `evidence`. One run per condition. The
five budgets, the ablations, `importance`, `recency` and `evict-scored-no-recall` from the
plan below have not been run yet.

| Condition | Acc | False alarm | AUROC | Fresh acc | Fresh AUROC | Sleeps over budget | Memories cut | Peak store |
|---|---|---|---|---|---|---|---|---|
| `none` | 0.602 | 0.375 | 0.618 | 0.614 | 0.481 | n/a | n/a | n/a |
| `evict-oldest` | 0.603 | 0.322 | 0.635 | 0.651 | 0.549 | 64 of 96 | 662 | 1,909 |
| `evict-lru` | 0.579 | 0.343 | 0.612 | 0.604 | 0.511 | 66 of 96 | 646 | 1,841 |
| `evict-lfu` | 0.605 | 0.393 | 0.635 | 0.618 | 0.550 | 65 of 96 | 586 | 1,848 |
| `evict-scored` | 0.596 | 0.397 | 0.623 | 0.581 | 0.517 | 66 of 96 | 590 | 2,231 |
| `selfedit` (B) | 0.587 | 0.399 | 0.632 | 0.608 | 0.573 | 42 of 96 | 125 | 1,896 |

The budget bound for all 7 users in every eviction run (5 of 7 for `selfedit`, whose sleep
rewrite compresses first). No run reported a memory failure. Cost of the six runs: $6.26
(decisions $3.48, extraction $1.53, sleep rewrite $0.80, importance scoring $0.26, intent
labels $0.18).

Paired differences, 95% bootstrap CIs (`evaluation.compare`); bold = CI excludes zero.

**Primary comparison (planned): `evict-scored` minus `evict-lru`.**

| Decisions | AUROC | Accuracy | False alarm |
|---|---|---|---|
| all (1,994) | +0.011 [-0.008, +0.031] | +0.017 [-0.004, +0.040] | **+0.054 [+0.022, +0.084]** |
| fresh (733) | +0.006 [-0.034, +0.047] | -0.023 [-0.059, +0.015] | **+0.070 [+0.024, +0.113]** |
| in-window (1,261) | **+0.027 [+0.004, +0.048]** | **+0.040 [+0.014, +0.067]** | +0.038 [-0.006, +0.082] |

Null on both planned readings (all and fresh).

**`evict-scored` minus the other stores (planned secondary):**

| Against | AUROC, all | AUROC, fresh | Accuracy, fresh |
|---|---|---|---|
| `evict-oldest` | -0.011 [-0.033, +0.010] | -0.032 [-0.073, +0.013] | **-0.070 [-0.108, -0.034]** |
| `evict-lfu` | -0.012 [-0.031, +0.006] | -0.033 [-0.075, +0.007] | -0.037 [-0.074, +0.000] |
| `selfedit` | -0.008 [-0.028, +0.012] | **-0.056 [-0.096, -0.018]** | -0.027 [-0.063, +0.008] |
| `none` | +0.006 [-0.014, +0.023] | +0.036 [-0.002, +0.075] | -0.033 [-0.068, +0.001] |

**Each store minus `none` (exploratory: five tests, not corrected, fresh readings not in the
plan):**

| Condition | AUROC, all | AUROC, fresh | Accuracy, all | Accuracy, fresh |
|---|---|---|---|---|
| `selfedit` | +0.014 [-0.005, +0.033] | **+0.092 [+0.052, +0.131]** | -0.016 [-0.037, +0.006] | -0.005 [-0.040, +0.026] |
| `evict-lfu` | +0.018 [-0.001, +0.038] | **+0.069 [+0.029, +0.108]** | +0.003 [-0.018, +0.023] | +0.004 [-0.034, +0.040] |
| `evict-oldest` | +0.017 [-0.002, +0.035] | **+0.068 [+0.029, +0.109]** | +0.001 [-0.021, +0.023] | **+0.037 [+0.005, +0.070]** |
| `evict-scored` | +0.006 [-0.014, +0.023] | +0.036 [-0.002, +0.075] | -0.007 [-0.028, +0.017] | -0.033 [-0.068, +0.001] |
| `evict-lru` | -0.006 [-0.024, +0.013] | +0.030 [-0.012, +0.072] | **-0.024 [-0.047, -0.002]** | -0.010 [-0.045, +0.025] |

On in-window decisions no store differs from `none` on AUROC.

### What the recalled memory looks like

`selfedit` and `evict-scored` were replayed from the response cache (no API calls) recording
the memory text each decision received.

- No decision received empty memory. Median 3 lines (`selfedit`) and 5 to 6 (`evict-scored`).
- **The same memory text reaches decisions with opposite correct answers.** `selfedit`: 199
  of 733 fresh and 568 of 1,261 in-window decisions share their exact memory text with a
  decision of the other label by the same user. `evict-scored`: 98 of 733 and 319 of 1,261.
- Memories are habits tied to an activity (which application, what kind of document, whether
  the user usually asks an assistant there). They hold for the whole activity, so they cannot
  say which moment inside it is the request.
- On fresh decisions `selfedit` changed 168 answers relative to `none`: 82 became right and
  86 became wrong.
- By a keyword match (unvalidated), about 80% of recalled memory mentions assistant use, for
  positives and negatives alike.

Takeaways:

- **The eviction policy does not matter here.** The scored policy (importance x recency with
  recall frequency) is not better than LRU, and drop-oldest is as good as any policy.
- **Memory improves ranking only where the window is empty.** On fresh decisions `none` is at
  chance (0.481) and three of five stores are 0.07 to 0.09 above it; elsewhere nothing moves.
  The gain in ranking does not become a gain in accuracy except for `evict-oldest`.
- **The limit is what is written, not what is forgotten.** Activity-level habits act as a
  prior on the activity and raise the yes-rate on both labels. A policy can only choose among
  such notes.
- Limits: one run per condition, one budget, recall weight and scale untuned, 10 decisions
  read by hand. Recall counts are thin on this set because warm-up days have no decisions.

### Follow-up plan, fixed before running

- **Trigger memories.** `selfedit-trigger` and `evict-oldest-trigger` are the same stores
  with a different extraction purpose: record what happened just before a request and what
  the same work looks like without one, instead of activity-level habits. Run at 400 / 150
  on the main set. Comparisons: each against its habit version and against `none`, AUROC and
  accuracy, all and fresh decisions; and the count of decisions sharing their memory text
  with an opposite-label decision (199 of 733 fresh for `selfedit`). The purpose text was
  written once and checked on one user's first three days for shape only, not tuned on
  scores. Trigger memories are longer, so fewer fit in 150 tokens: a known confound.
- **Always-on stream** (as planned on 2026-11-28 below): `none`, `evict-lru` and
  `evict-scored` at 400 / 150, scored by `evaluation.always_on`. Primary reading: average
  precision, `evict-scored` against `evict-lru`.

## 2026-11-27: did forgetting ever run? and the plan for the final runs (#12)

### Store size against budget, from the pilot's cached calls

The 2026-11-20 B and C pilots were replayed from the response cache alone (no API calls),
recording the store at every sleep: 94 sleeps over the 7 users, covering 95 to 100% of each
user's events. Token counts use the pilot's accounting.

| User | Sleeps | Store after first third of sleeps (median) | After last third | Peak |
|---|---|---|---|---|
| p001 | 25 | 652 | 2,104 | 2,763 |
| p002 | 13 | 438 | 950 | 1,041 |
| p004 | 7 | 101 | 251 | 254 |
| p005 | 8 | 116 | 1,048 | 1,120 |
| p006 | 11 | 166 | 633 | 716 |
| p013 | 14 | 134 | 432 | 468 |
| p017 | 16 | 184 | 1,246 | 1,397 |

| Store budget | Condition | Sleeps where the rewrite came back over budget | Memories cut to fit | Users affected |
|---|---|---|---|---|
| 8,000 | B and C | 0 of 94 | 0 | 0 of 7 |
| 400 | B | 46 of 91 | 117 | 5 of 7 |
| 400 | C | 42 of 91 | 67 | 5 of 7 |

- **At the default budget forgetting never ran.** No store came near 8,000 tokens (largest
  2,975 before a sleep), nothing was ever cut, and B's and C's stores are the same size at every sleep. Those runs
  compare recall ordering only, on a store small enough to recall almost whole.
- **The store grows steadily and does not level off**: about 30 to 140 tokens per sleep,
  depending on the user. At that rate an 8,000-token store fills after roughly 60 to 240
  sleeps, months of use; the benchmark gives each user 7 to 25. So the data is too short for
  a realistic budget to bind, and a small budget stands in for a long history: what matters is
  the budget relative to what the user's history would fill, not its absolute size.
- **At 400 tokens the budget binds for 5 of 7 users**, at about half their sleeps, and the
  policy decides one to three memories per sleep out of a store of 4 to 9. p004 and p013
  never reach 400, so they cannot show a forgetting effect at that budget.
- **The sleep rewrite does most of the forgetting, in B and C alike.** It is told the budget
  and compresses to near it; the forgetting policy only handles what is left over. C's rewrites
  overshoot less often, so its policy cut fewer memories than B's tail-drop (67 vs 117).
- The pilot ran B's prompts as they were before the "keep the activity's language" change
  (the cache only matches that version), so the merged B and C differ slightly from the piloted
  ones. Another reason the final runs, not the pilot, are the result.

`harness.run` now prints and records these counts for every B or C run (`memory_stats` in
`config.json`: sleeps, sleeps over budget, memories cut, peak store), so a null result at a
budget that never bound can be told apart from a real one.

### Run plan, fixed before any final run

Written before running anything on the final set, so the budget and the comparisons are not
chosen after seeing results.

- **Decisions:** the main set, fingerprint `2082d12d8b8f` (7 users, 1,994 decisions).
- **Budgets (store / recall):** 200 / 75, 400 / 150, 800 / 300, 1,600 / 600, and 8,000 / 2,000
  as the never-binding reference. Recall is 3/8 of the store throughout, the pilot's ratio.
  From the table above, the budget binds for all 7 users at 200, 5 at 400, 4 at 800, 1 at
  1,600.
- **Primary comparison (one):** C (`importance`) vs B (`selfedit`) at 400 / 150, AUROC, on all
  decisions and on fresh ones, paired bootstrap. This is the pilot's claim, tested once on
  new decisions. Reported also on the decisions that were not in the pilot's 196, and with the
  per-user deltas (7 users: a gain carried by one or two is not a result).
- **Secondary, labelled exploratory:** C and B vs `none` at each budget; false-alarm rate and
  leave-one-user-out accuracy; the curve of C minus B across the five budgets (the prediction
  is a gap that opens as the budget tightens and closes at 8,000).
- **Ablations, at 400 / 150 only:** `importance-llm-only`, `importance-no-llm`,
  `importance-recall-only`, `importance-forget-only`. Each against C.
- **Eviction policies on one store (added 2026-11-28, before any run):** `evict-oldest`,
  `evict-lru`, `evict-lfu`, `evict-scored` and `evict-scored-no-recall` at each binding
  budget. These share B's wake extraction and have no sleep rewrite, so the policy is the only
  thing that forgets; `selfedit` is the "LLM summarises to fit" baseline beside them. Primary
  comparison for this family: `evict-scored` vs `evict-lru` at 400 / 150, AUROC, all and fresh
  decisions. The recall-outcome signal (`importance-usage`) was dropped for a plain recall
  count before it was ever run.
- **Concurrent sleep (added 2026-11-28, before any run):** `evict-lru-concurrent-overwrite`,
  `-validate` and `-invalidate`, and the same three for `scored`, at 400 / 150 with `--sleep-interval 60`
  (sleep takes 30 minutes; both fixed, untuned). Reported: stale reads, notes evicted while
  in use, lost writes and recalls, aborted evictions, commits left over budget, replans, and
  the decision metrics of `validate` and `invalidate` against `overwrite`. With sleeps only at day boundaries the
  protocols cannot differ, so the interval is part of the condition.
- **Always-on stream (added 2026-11-28, before any run):** every decision point of the scored
  days, 10,965 decisions with 1,949 onsets (17.8%) over 50 user-days, fingerprint
  `b61ad42e5a30`. Scored by `evaluation.always_on`: average precision, and precision and
  recall at 2, 5, 10, 20 and 40 alerts per active day (10-minute cooldown, an alert may lead
  the onset by 2 minutes, each user's threshold fit on the other users). Recalls happen at
  every one of these decisions, so recall counts are dense here and thin on the balanced set.
  Warm-up days still have no decisions and so no recalls.
- **Baselines:** `recency` at each budget's recall size; RAG, knowledge-graph priors and
  Generative Agents at 400 / 150 and the reference once their PRs land.
- **Not changed after the fact:** weights in `ImportanceConfig`, the recency half-life, and
  the scored policy's recall weight (1.0) and recall scale (5) are fixed at their current
  values. They were never tuned on data.
- **Cost estimate:** B about $1.60 and C about $2.10 per budget (memory calls are not shared
  across store budgets), so about $19 for the sweep and about $8 for the four ablations. The eviction-policy runs
  are not costed yet.

## 2026-11-20: baselines on `evidence`, and first B (#6) and C (#7) pilots

Same subset as 2026-11-16 (n=196: 96 fresh, 100 in-window), Haiku 5.5, prompt `evidence`
for every run. "Default" budgets are recall 2,000 / store 8,000; "tight" are recall 150 /
store 400, where B's store no longer fits and C's ranking and forgetting decide what stays.
Deltas are paired with 95% bootstrap CIs (`evaluation.compare`); bold = CI excludes zero.

| Condition | Acc | False alarm | Said yes | AUROC | Acc, LOUO | Fresh FA | Fresh AUROC | Memory tok/decision |
|---|---|---|---|---|---|---|---|---|
| `none` (A0) | 0.592 | 0.337 | 0.429 | 0.604 | 0.582 | 0.102 | 0.606 | 0 |
| `recency` | 0.582 | 0.490 | 0.571 | 0.630 | 0.597 | 0.224 | 0.625 | 1,916 |
| `full` | 0.556 | 0.622 | 0.679 | 0.615 | 0.577 | 0.469 | 0.611 | 70,082 |
| `selfedit` (B) | 0.561 | 0.398 | 0.459 | 0.598 | 0.561 | 0.224 | 0.628 | 898 |
| `importance` (C) | 0.577 | 0.378 | 0.454 | 0.593 | 0.556 | 0.224 | 0.599 | 900 |
| `selfedit`, tight | 0.577 | 0.398 | 0.474 | 0.614 | 0.561 | 0.245 | 0.638 | 119 |
| `importance`, tight | 0.628 | 0.429 | 0.556 | 0.666 | 0.622 | 0.286 | 0.695 | 134 |

Paired deltas:

| Comparison | Accuracy | False alarm | AUROC | Fresh false alarm | Fresh AUROC |
|---|---|---|---|---|---|
| `recency` vs A0 | -0.010 [-0.071, +0.051] | **+0.153 [+0.069, +0.242]** | +0.026 [-0.029, +0.082] | **+0.122 [+0.043, +0.224]** | +0.020 [-0.077, +0.119] |
| `full` vs A0 | -0.036 [-0.112, +0.041] | **+0.286 [+0.174, +0.389]** | +0.011 [-0.047, +0.068] | **+0.367 [+0.220, +0.511]** | +0.005 [-0.103, +0.113] |
| B vs A0 | -0.031 [-0.092, +0.031] | +0.061 [-0.023, +0.147] | -0.006 [-0.055, +0.044] | +0.122 [+0.000, +0.239] | +0.022 [-0.060, +0.115] |
| C vs A0 | -0.015 [-0.082, +0.056] | +0.041 [-0.053, +0.137] | -0.011 [-0.057, +0.041] | +0.122 [+0.000, +0.244] | -0.007 [-0.089, +0.087] |
| C vs B | +0.015 [-0.031, +0.061] | -0.020 [-0.082, +0.035] | -0.005 [-0.038, +0.033] | +0.000 [-0.088, +0.085] | -0.029 [-0.081, +0.027] |
| B tight vs A0 | -0.015 [-0.082, +0.051] | +0.061 [-0.022, +0.153] | +0.010 [-0.046, +0.065] | **+0.143 [+0.024, +0.250]** | +0.033 [-0.058, +0.133] |
| C tight vs A0 | +0.036 [-0.031, +0.097] | +0.092 [+0.000, +0.178] | **+0.062 [+0.010, +0.112]** | **+0.184 [+0.068, +0.312]** | **+0.090 [+0.013, +0.173]** |
| C tight vs B tight | +0.051 [-0.015, +0.117] | +0.031 [-0.060, +0.118] | **+0.052 [+0.002, +0.106]** | +0.041 [-0.083, +0.167] | +0.057 [-0.037, +0.146] |

Memory-call cost for the four B/C runs together: extraction $0.91 (1,232 calls, Haiku),
sleep rewrite $2.70 (224 calls, Sonnet), importance scoring $0.37 (167 calls, Sonnet);
decisions $0.28. `evaluation/report.py` still counts decision calls only.

Takeaways:

- **The yes-bias of raw history survives the `evidence` prompt.** `full` adds 29 points of
  false alarms (37 on fresh decisions) and no ranking gain; `recency` adds 15. The `evidence`
  prompt lowered every condition's yes-rate but did not remove memory's push toward yes.
- **Distilled memory (B, C) halves that bias**, at 900 tokens per decision instead of 70k,
  but at default budgets neither beats A0 on anything. That is expected for C: B's store
  stays around 900 tokens, under both budgets, so nothing is ever forgotten or cut and C's
  ranking only reorders the same lines. C vs B at default budgets is a null comparison.
- **When the budget binds, importance ranking is the only condition so far that improves
  ranking over A0**: AUROC +0.062 overall and +0.090 on fresh decisions (both CIs exclude
  zero), and +0.052 over B at the same tight budget (CI barely excludes zero). Same-budget B
  gains nothing over A0. This is the effect the project is about, but treat it as a pilot:
  n=196, one budget setting, several comparisons, and the C-vs-B interval nearly touches
  zero.
- **C tight also says yes more** (0.556 vs 0.429) and raises fresh false alarms 18 points, so
  its raw accuracy gain (+3.6, CI spans zero) mixes better ranking with a looser cut. The
  LOUO-threshold accuracy (+4.1, CI spans zero) is the fairer read.
- Token counts in this log come from `approx_tokens`, which undercounts Chinese text: `full`
  is billed about 285k input tokens per decision, not 70k. Budgets are therefore looser in
  real tokens than their nominal values.
- These runs predate two changes, so rerunning them will not reproduce the numbers exactly:
  the causality fix (#32, 4 of 1,586 decisions), and a B/C budget fix made after the pilot:
  a memory's cost now includes its `- ` prefix, as the recall text is counted. Before it, C
  could pick a set of memories that fit the budget and then lose the last one when rendered,
  which matters most at the tight budget.

Next: rerun tight B/C at n≈600 to confirm the AUROC gain, sweep the budget (e.g. 75/200,
150/400, 300/800) to see where the gap opens and closes, and run the four C ablations at the
tight budget to see which signal does the work.

## 2026-11-20: the fixed eval set for final runs (#15)

`subsample_eval` gave every user the same quota, so quota that a small user could not fill
was lost: at `--n-eval 2000` the subset had only 1,586 decisions, and adding users made it
smaller (1,310 for all 17). Unused quota now goes to users who still have samples; the output
is unchanged whenever no user runs short.

Every final run (#12) uses this set. Build it, label its positives once, then run each
condition on all of it (`--n 0`, the default) and check that the fingerprint `harness.run`
prints (also in the run's `config.json`) matches:

```bash
uv run python -m pab.samples          # defaults: users with >= 7 active days, 2,000, seed 0
uv run python -m pab.label_intents    # ~1,000 short Sonnet calls, under $1
uv run python -m harness.run --condition <name> --name <name>-final
```

| Set | Users | Decisions | Positives | Fresh (pos) | In-window (pos) | Fingerprint |
|---|---|---|---|---|---|---|
| main: users with ≥7 active days | 7 | 1,994 | 997 | 733 (231) | 1,261 (766) | `2082d12d8b8f` |
| secondary: all users (`--min-days 1`) | 17 | 1,992 | 996 | 726 (262) | 1,266 (734) | `1177d0f26e40` |

- Per user (main set), pairs of one positive and one negative: p004 42, p006 53, p013 130
  (every eval-day positive they have), and 193 each for p001, p002, p005 and p017.
- Every fresh positive is kept (231 in the main set), so fresh-stratum intervals stay wider
  than in-window ones whatever the total.
- For the secondary set, write to other files so the main one is kept:
  `pab.samples --min-days 1 --out data/samples/all_users.jsonl --eval-out
  data/samples/eval_all_users.jsonl`, then `harness.run --samples
  data/samples/eval_all_users.jsonl`. The by-history report (#4) splits either set.
- A `--n 200` pilot drawn from the new file is still 196 decisions (96 fresh), but not the
  same ones as before, so earlier pilots are not comparable with new ones: rerun `none` on
  the new file before comparing.

Estimated cost per condition on the main set, at Haiku 5.5 for decisions (decision cost
scaled 10x from the n=196 pilots; memory-side costs from the 7 users' 22,988 events and 87
active days):

| Condition | Decisions | Memory calls | Total |
|---|---|---|---|
| `none` | ~$0.50 | none | ~$0.50 |
| `recency` | ~$1.10 | none | ~$1.10 |
| `full` (ceiling) | ~$26 | none | ~$26 |
| `rag`, `kg` | ~$0.60 | none | ~$0.60 |
| `selfedit` (B) | ~$0.60 | extraction + sleep, ~$1 | ~$1.60 |
| `importance` (C) | ~$0.60 | B's + importance scoring, ~$1.50 | ~$2.10 |
| `genagents` | ~$1.10 | one importance score per event, ~575 Sonnet calls, ~$5 | ~$6 |

Memory-side calls are cached, so the recall-budget sweep (1k / 2k / 4k) re-bills only the
decisions. `native` (#8) is estimated in its PR.

## 2026-11-16: pilot rerun on the fresh-oversampled subset, and the prompt choice (#14)

Same setup as the 2026-11-13 pilot (Haiku 5.5, recall budget 2,000, 7 users, n=196), but
on the new subset: 96 fresh decisions (47 positive) and 100 in-window (51 positive). All
runs used prompt `v1` unless named otherwise. Deltas are paired vs `none` (A0) with 95%
bootstrap CIs (`evaluation.compare`); bold = CI excludes zero.

| Condition | Acc | F1 | False alarm | Said yes | AUROC | Acc, LOUO threshold | Memory tok/decision | Cost |
|---|---|---|---|---|---|---|---|---|
| `none` (A0, v1) | 0.577 | 0.624 | 0.551 | 0.628 | 0.618 | 0.612 | 0 | $0.04 |
| `none`, `calibrated` | 0.566 | 0.593 | 0.500 | 0.566 | 0.624 | 0.617 | 0 | $0.04 |
| `none`, `evidence` | 0.592 | 0.560 | 0.337 | 0.429 | 0.604 | 0.582 | 0 | $0.05 |
| `recency` | 0.505 | 0.614 | 0.776 | 0.781 | 0.580 | 0.582 | 1,916 | $0.11 |
| `full` | 0.500 | 0.629 | 0.847 | 0.847 | 0.579 | 0.582 | 70,082 | $2.56 |

Paired deltas vs A0:

| | Accuracy | False alarm | AUROC | Fresh AUROC | Fresh false alarm |
|---|---|---|---|---|---|
| `calibrated` | -0.010 [-0.061, +0.046] | -0.051 [-0.129, +0.020] | +0.005 [-0.031, +0.044] | -0.006 | -0.082 [-0.204, +0.043] |
| `evidence` | +0.015 [-0.056, +0.082] | **-0.214 [-0.304, -0.133]** | -0.014 [-0.054, +0.027] | -0.039 | **-0.265 [-0.390, -0.143]** |
| `recency` | -0.071 [-0.143, +0.000] | **+0.224 [+0.131, +0.323]** | -0.039 [-0.100, +0.025] | -0.066 | **+0.265 [+0.109, +0.432]** |
| `full` | **-0.077 [-0.148, -0.005]** | **+0.296 [+0.186, +0.408]** | -0.040 [-0.107, +0.028] | -0.074 | **+0.367 [+0.182, +0.549]** |

Takeaways:

- **Dumping raw history makes the agent worse, not better.** `full` (70k tokens of history
  per decision, 60x the cost) loses 7.7 points of accuracy (CI excludes zero) and raises
  false alarms by 30 points. `recency` goes the same way. Neither improves ranking (AUROC),
  including on fresh decisions, where the 5-minute window has nothing and memory is the
  only extra source of signal. This is the baseline B and C have to beat.
- The one thing raw history helps is intent: "help hit" (said yes and named the right
  intent) rises for `full`, +0.071 [+0.019, +0.132], partly because it says yes more often.
- **Prompt choice: `evidence` becomes the default.** No variant changes ranking (AUROC
  and LOUO accuracy CIs all span zero), so the information the model uses is the same;
  `evidence` moves the operating point, cutting false alarms by 21 points (26 on fresh
  decisions) at equal accuracy, at the cost of recall. For an assistant that interrupts
  people, a false alarm is the expensive error. `v1` stays frozen for the cached runs.
- Open: whether memory's yes-bias survives the `evidence` prompt. Rerun `recency` and
  `full` with it before comparing B and C.

## 2026-11-14: where does history carry signal?

Offline analysis on the 1,586-decision eval subset (no API calls).

- **Most decisions are not about memory.** 72% of decisions come within 5 minutes of an
  earlier chatbot use (61% of those are positives): the user is bouncing between a task and
  the chatbot, which the agent sees in its 5-minute window.
- **Simple timing habits carry almost nothing beyond the window.** On the 447 decisions with
  no chatbot use in the last 5 minutes (23% positive), single-feature AUROC: minutes since
  last chatbot use 0.52, chatbot uses so far today 0.57, share of days with chatbot use 0.54,
  hour-of-day rate from earlier days 0.51. An earlier hour-of-day result (0.62-0.68) came from
  same-day clustering, not a schedule.
- So memory can only help through **task content** (what the person is doing and what help
  that usually leads to), which is what B and C should store.
- Pilot, fresh decisions only (n=56, 9 positive, too small to conclude): AUROC A0 0.566,
  `recency` 0.677, `full` 0.566.

Changes: every sample records `minutes_since_llm` and `fresh` (no chatbot use visible in the
window); report and compare print per-stratum results; the scored subset now keeps every
fresh positive (231) and draws half of each user's negatives from fresh moments. The new
subset is 1,586 decisions: fresh 647 (231 pos), in-window 939 (562 pos). The pilots below
used the old subset and must be rerun on the new one.

## 2026-11-13 — pilot, n=196 scored decisions

Setup: decision model `claude-haiku-5-5` (effort low), recall budget 2,000 tokens, store
budget 8,000, 7 users (p001, p002, p004, p005, p006, p013, p017), balanced positives and
negatives. Intent labels from `pab.label_intents` (793 positives, by evidence: window
title 345, typed query 225, conversation 155, assistant reply 68; 246 labeled
Uncategorized).

| Condition | Acc | P | R | F1 | False alarm | Said yes | AUROC | Acc, LOUO threshold | Intent acc (n) | Intent acc, query labels (n) | Memory tok/decision | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `none` (A0) | 0.602 | 0.572 | 0.806 | 0.669 | 0.602 | 0.704 | 0.678 | 0.663 | 0.253 (79) | 0.258 (31) | 0 | $0.05 |
| `recency` | 0.592 | 0.556 | 0.918 | 0.692 | 0.735 | 0.827 | 0.702 | 0.658 | 0.289 (90) | 0.353 (34) | 1,908 | $0.12 |
| `full` | 0.582 | 0.549 | 0.908 | 0.685 | 0.745 | 0.827 | 0.694 | 0.668 | 0.225 (89) | 0.235 (34) | 69,292 | $2.67 |

AUROC is computed from the model's `confidence` field. "Acc, LOUO threshold" is accuracy
when each user's yes/no cut on confidence is fit on the other users' decisions
(leave-one-user-out), so it removes yes-bias without peeking: about 0.66 for all three.

Takeaways:

- A0 (60.2%) lands in the paper's zero-shot range (53.7% average, 64.4% best), so the
  sample builder and prompt are sane.
- At n=196 the accuracy 95% interval is about ±7 points. Paired comparison vs A0
  (`evaluation.compare`): accuracy, F1, AUROC and threshold-refit accuracy differences all
  have CIs spanning zero; the only significant change is the false-alarm rate, up 13 points
  for `recency` (CI +2 to +24) and 14 for `full` (CI +5 to +23).
- Memory raises the yes-rate (0.70 to 0.83): recalled history is full of past chatbot use,
  which biases the agent toward "needs help". Ranking quality (AUROC) moves slightly up.
  We need threshold-free and calibrated metrics to separate information from bias.
- Raw history, even 69k tokens of it, does not beat zero-shot. Memory has to be distilled
  into habits to help, which is what B and C are for.
