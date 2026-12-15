# [TITLE: TODO(all)]

<!--
Write-up skeleton for #13. Drafted: 1 Introduction, 2 Related work, 4 Benchmarks and setup.
Everything else is a skeleton line for its owner.

Conventions
- [owner] after a heading: who writes it (split from #13).
- TODO(owner): a gap that owner fills.
- [CHECK CITATION]: a work whose authors, year or title has not been checked. Check before submission.
- Every number has an HTML comment naming its source. "results.md YYYY-MM-DD" is the dated entry in
  docs/results.md. The 2026-12-02 entry (LongMemEval harness) exists only on branch
  harness/recall-loop (0ae7a3e); every other entry is on main (63f59af) as well.
- No number here comes from anywhere except docs/results.md and README.md. Numbers that so far
  exist only in issue comments (GLM harness runs on #46, RAG/KG rows on #9/#10) are left as TODOs.
-->

<!-- Working title candidates, TODO(all): pick one or replace.
- "What should a proactive assistant remember? A wake/sleep memory harness on ProAgentBench and LongMemEval"
- "Writing, keeping and forgetting notes for a proactive assistant" -->

## Abstract [all; TODO(rsingh135) final pass]

TODO(all): 150 to 200 words. One sentence each: the problem (deciding when to help from a long history); the harness (wake-time notes, sleep-time cut to a budget); the two benchmarks; two or three findings from Section 1, with numbers; the main limitation (one model for the harness rows, dev split only). Write last.

---

## 1 Introduction [tom05919] (DRAFT)

A proactive assistant watches what a person is doing and decides, at each moment, whether to offer help. Both errors cost something: a needless interruption wastes attention, and silence leaves the person to ask alone. The signal is often in earlier days, not on the screen: which kinds of work lead this person to a chatbot. That history grows without bound, and once it exceeds the model's context it cannot be read whole. The assistant needs a memory that decides what to write down, what to keep, and what to show when it decides.

We study a wake/sleep memory harness. During wake, the agent reads a user's activity in order. For each batch of events, one model call returns operations that add, update or delete notes. During sleep, between days or conversations, the store is cut to a fixed token budget. Either a model rewrites the store, or an eviction policy decides what goes: oldest first, least recently used, least frequently used, or a score of importance and recency. At decision time, recall shows the most relevant notes within a smaller budget. Only the memory module differs between conditions.

Two benchmarks test the two halves of the problem. ProAgentBench [CHECK CITATION] holds screen-activity logs from 17 users. We turn them into decisions: is this person about to ask an AI assistant for help, and with what intent? LongMemEval (Wu et al. 2024) asks questions whose answers lie in about 48 earlier chat sessions. <!-- README.md --> The first measures whether memory helps the decision. The second measures whether the memory keeps the facts a later question needs.

Our findings:

- **On ProAgentBench, the eviction policy does not matter.** The planned comparison, importance-and-recency eviction against least-recently-used, is null: AUROC +0.011 [-0.008, +0.031] over 1,994 decisions. <!-- results.md 2026-11-28, "Primary comparison (planned)", all decisions -->
- **Memory helps only where the agent's 5-minute window shows no chatbot use.** On those decisions the agent without memory is at chance (AUROC 0.481). The self-editing store is +0.092 [+0.052, +0.131] above it (exploratory, uncorrected). On in-window decisions, no store differs from no memory on AUROC. On the always-on stream, neither store tested beats no memory. <!-- results.md 2026-11-28, main table and "Each store minus `none`"; 2026-11-29, "Always-on stream" -->
- **The notes, not the forgetting, are the limit.** The notes are habits tied to an activity, so the same text reaches decisions with opposite answers (199 of 733 fresh decisions for the self-editing store). <!-- results.md 2026-11-28, "What the recalled memory looks like" -->
- **On LongMemEval, 2,000 tokens of memory come close to the whole history, and how close depends on the model.** With Qwen3.6-35B-A3B at minimal effort, the best harness scores 0.780 [0.713, 0.847] on 150 development questions, from under 2% of the history. The whole history scores 0.720 [0.647, 0.787], and the evidence sessions alone score 0.827 [0.767, 0.887]. That comparison is unpaired and the intervals overlap, so it does not show the harness is better. On GLM-5.3, which reads long contexts well, the same harness scores 4 to 5 points below the whole history (paired, not significant). TODO(owner): paired Qwen test once the per-question grades are joined. Against plain retrieval at the same budget, the harness gains 18 questions and loses 3 (p = 0.0015). <!-- results.md 2026-12-02 (recall-loop), Setup, "What each addition bought" -->
- **Deleting notes is costly, and a better policy is not the fix.** Least-recently-used eviction with deletion scores 0.387 [0.307, 0.467]. Oldest-first does no better (4 gained, 6 lost, p = 0.75). An oracle that never evicts a note written from an evidence turn scores 0.640 [0.560, 0.713]. Demoting evicted notes to an archive that recall still searches, and quoting the raw record, scores 0.780 and beats the oracle (31 gained, 10 lost, p = 0.0015). <!-- results.md 2026-12-02, "Forgetting: deletion, policy, and an oracle" -->
- **How much a harness can add depends on the model and its effort.** Without a harness, GLM-5.3 at maximum effort scores 0.920 on both the full history and the evidence sessions. From minimal to maximum effort, Qwen's gap to its ceiling shrinks from 11 points to 6. <!-- results.md 2026-11-30 (#37), "More reasoning", dev split --> When the history no longer fits the model (about 500 sessions, 30 questions), the newest 260,000 tokens score 0.167 and the harness 0.633 (16 gained, 2 lost, p = 0.0013). <!-- results.md 2026-12-02, "500-conversation histories" -->

TODO(rsingh135): the README's question ("does ranking memories by importance help?") has no final-set answer in results.md. C against B at 400 / 150 (#12) is not reported; the only numbers are the n = 196 pilot of 2026-11-20. Keep that framing, or use the eviction framing drafted here.
TODO(rsingh135, TyMcMan): the GLM harness rows (#46) are not in results.md. On GLM the harness is below `full`. Add the rows to results.md, then add one sentence here.
TODO(all): closing paragraph with the section map.

---

## 2 Related work [tom05919] (DRAFT)

<!-- Follows Tom's outline on #13. Additions not in that outline are marked "added" in a comment; cut freely. -->

**Proactive assistance.** Horvitz (1999) frames mixed-initiative systems as weighing the expected value of acting against the cost of interrupting the user, under uncertainty about the user's goals. <!-- added --> Proactive Agent [CHECK CITATION] studies LLM agents that offer help from observed activity without being asked. ProAgentBench [CHECK CITATION] (arXiv 2602.04482, as linked in README.md) records real screen activity and the moments users turned to an AI assistant. It asks when to help and with what intent. We use its event logs, but build our own decision samples because its labeled samples are not released. <!-- README.md --> We study one input to that decision, memory of the user's past.

**Memory that writes and edits notes.** MemGPT (Packer et al. 2023) lets the model manage its own memory, moving information between the context window and external storage through function calls. Mem0 [CHECK CITATION] extracts facts from conversations and applies add, update and delete operations to a store. A-MEM [CHECK CITATION] keeps memories as linked notes that are revised as new ones arrive. Our wake step belongs to this family. Retrieval-augmented generation (Lewis et al. 2020) is the alternative that writes nothing and searches the raw record. <!-- added --> We compare the two at the same token budget.

**What to keep and what to forget.** Generative Agents (Park et al. 2023) keep every observation and rank retrieval by recency, model-rated importance and relevance. Importance there shapes what is retrieved, not what is forgotten. MemoryBank [CHECK CITATION] forgets on a decay curve modeled on Ebbinghaus, with recalled memories reinforced. We treat the note store as a fixed-capacity cache and compare eviction policies directly (oldest, LRU, LFU, and an importance score), together with an oracle that bounds what any policy could keep.

**Sleep-time compute.** Sleep-time compute [CHECK CITATION] has a model process its context offline, before queries arrive, so less work is needed at query time. Reflection in Generative Agents is a similar offline step. Our sleep phase is offline work of this kind, under a token budget. The wake/sleep name is an analogy to memory consolidation (McClelland et al. 1995), not the wake-sleep algorithm of Hinton et al. (1995). <!-- added -->

**Long conversations and long context.** LongMemEval (Wu et al. 2024) tests five memory abilities over long multi-session chat histories: information extraction, multi-session reasoning, temporal reasoning, knowledge updates and abstention. LoCoMo (Maharana et al. 2024) tests memory over very long conversations spanning many sessions. Lost in the Middle (Liu et al. 2023) shows that models use information at the start or end of a long context better than information in the middle. Our full-history baselines measure the overall loss from a long context (whole history against evidence sessions only) and how reasoning effort changes it, though not where in the context the loss comes from.

**LLM judges.** Zheng et al. (2023) report that strong LLM judges agree with human preferences about as often as humans agree with each other. They also document position, verbosity and self-enhancement biases. LongMemEval's own protocol grades with an LLM judge [CHECK CITATION: judge model and prompts]. Ours uses a different judge and our own prompts (Section 4.4).

TODO(tom05919): check each [CHECK CITATION] against the paper itself: authors, year, venue and the one-line description. Drop any that cannot be confirmed.

---

## 3 Method [rsingh135]

- 3.1 **The wake/sleep loop.** The `MemoryModule` protocol (`observe`, `recall`, `consolidate`), the two budgets (store and recall), and the rule that only the memory module differs between conditions.
- 3.2 **Wake: note writing.** Batched extraction returns add / update / delete operations. Notes are habits on ProAgentBench and facts from chat turns on LongMemEval. The model under test writes its own notes on LongMemEval.
- 3.3 **Sleep: fitting the budget.** Two families: an LLM rewrite of the whole store (`selfedit`, B), and the cache store with no rewrite, where an eviction policy alone forgets (`evict-oldest`, `-lru`, `-lfu`, `-scored`).
- 3.4 **Importance ranking** (C and `scored`). LLM rubric score, observed evidence and recall frequency, combined with recency, for retrieval and for forgetting. Weights fixed before any final run.
- 3.5 **Archive and record quotes** (LongMemEval recall). Evicted notes are demoted, not deleted. Recall quotes the raw turns behind notes, or anywhere in the record (`-record`). Embedding recall (`-dense`).
- 3.6 **Concurrent sleep.** Sleep as a background job sharing the store with wake. The coherence protocols `overwrite`, `validate`, `invalidate`, and the counters they report.
- 3.7 **Loss trace.** How far each evidence turn got: never noted, noted then dropped, kept but not recalled, recalled. It is an upper bound.

TODO(rsingh135): decide whether a method diagram is wanted. If it is, it becomes Figure 1 and the figures below are renumbered.

---

## 4 Benchmarks and setup [tom05919; 4.4 TyMcMan] (DRAFT)

**Table 1.** The two benchmarks side by side: what is decided or answered, units, eval set and fingerprint, held-out set, metrics, memory budgets. TODO(tom05919): build from 4.1 and 4.2.

### 4.1 ProAgentBench

ProAgentBench [CHECK CITATION] releases screen-activity logs from 17 users, about 28.5k events. Each event carries an application, a window title and a short summary, and is marked when it is a chatbot use. We use the JSON logs only. <!-- README.md -->

**A decision.** A decision is a moment in one user's log. A positive is the onset of a chatbot session: a chatbot event not preceded by another within 2 minutes. A negative is the start of a non-chatbot event, matched to a positive by user, split and preceding application. The agent sees the last 5 minutes of events, the current screen, and what its memory recalls. Nothing at or after the decision is visible. It answers four things: whether the person wants AI help now, one of 14 intent categories, the expected query, and a confidence. The first 40% of each user's active days only build memory. <!-- README.md; pab/samples.py defaults --> Most positives follow a chatbot use still visible in the window. We therefore report fresh decisions, those with none visible, separately. There, memory is the only signal beyond the screen. <!-- results.md 2026-11-14 -->

**Eval sets.** The main set has 1,994 decisions from the 7 users with at least 7 active days. Half are positive (997). 733 are fresh, of which 231 are positive. <!-- results.md 2026-11-20 (#15); fingerprint 2082d12d8b8f --> The other 10 users have never been run and are held out. <!-- results.md 2026-11-30 --> The always-on stream scores every decision point of the scored days: 10,965 decisions, 1,949 onsets (base rate 0.178), over 50 user-days. <!-- results.md 2026-11-29; fingerprint b61ad42e5a30 -->

**Metrics.**
- Accuracy, F1 and false-alarm rate of the yes/no answer.
- AUROC from the stated confidence, which separates ranking from the operating point.
- Intent on true positives only, against labels mapped once from the real queries.
- On the always-on stream: average precision, and precision and recall at a fixed number of alerts per day.
<!-- README.md; results.md 2026-11-29 -->

**Prompt and budgets.** Every run from 2026-11-20 on uses the `evidence` prompt. It warns that interruptions are costly and asks for the signals for and against before the decision. It cut false alarms by 21 points (-0.214 [-0.304, -0.133]) at equal accuracy and AUROC. <!-- results.md 2026-11-16 (#14) --> Memory runs use a 400-token store and a 150-token recall. At the default 8,000-token store, forgetting never ran: in a replay of the pilots, no store passed 2,975 tokens. <!-- results.md 2026-11-27 --> At 400 tokens the budget bound for all 7 users in every eviction run, and for 5 of 7 with the self-editing store, whose rewrite compresses first. <!-- results.md 2026-11-28 -->

### 4.2 LongMemEval

LongMemEval (Wu et al. 2024) has 500 questions over long histories of chat sessions. The question types are single-session (user, assistant, preference), multi-session, temporal reasoning and knowledge update, plus abstention questions. We use the S variant: about 48 sessions per question, 115k to 130k tokens by our ruler. <!-- README.md --> One stress test uses the M variant: a median of about 476 sessions and 1.2M tokens, on 30 questions. <!-- results.md 2026-12-02 -->

**Split.** The split was fixed before any run. Development uses 150 questions with every type in proportion: 138 answerable and 12 abstention (set `160d15d13ba2`). <!-- results.md 2026-12-02 --> The other 350 (set `4bdebd0c6aa9`) get one run per method, after the method is fixed. No harness method has used them. Baselines have; Appendix B says how. <!-- results.md 2026-11-30 -->

**Conditions.**
- `none`: the question alone, a floor.
- `full`: the whole history, with the oldest sessions dropped if it is over budget.
- `evidence`: only the sessions that hold the answer, a ceiling.
- `retrieval-*`: the most relevant passages at the harness's budget, with no notes and no model calls.
- `memory-*`: the harness. It reads every session turn by turn and sleeps after each conversation. It recalls 2,000 tokens from a 2,000-token store. The model under test writes the notes at its own effort. <!-- results.md 2026-12-02 -->

### 4.3 Models and endpoints

**Table 2.** Model, provider, role, context length, effort. TODO(tom05919): fill from the rows below.

- **ProAgentBench.** Claude Haiku 5.5 decides, at effort `low`, and writes wake notes. Claude Sonnet 5.5 rewrites the store at sleep, scores importance, and maps intent labels. <!-- harness/llm.py, memory/selfedit.py, pab/label_intents.py --> Kimi-K3.1-Pro and DeepSeek-V4.1-Flash run without memory at three explicit efforts, not at the harness's `low`. <!-- results.md 2026-11-30 (#38) --> TODO(tom05919): the decision model of the RAG and KG rows.
- **LongMemEval.** The models are Qwen3.6-35B-A3B (context 262,144), GLM-5.3 (1,048,576; its reasoning cannot be turned off), and Kimi-K3.1-Pro and DeepSeek-V4.1-Flash (1,048,576 each). All run on Sail Research's OpenAI-compatible endpoint at temperature 0. <!-- results.md 2026-11-30 (#37, #38) --> The harness rows in results.md are Qwen only. Embedding recall uses `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-BERT, Reimers and Gurevych 2019). <!-- memory/relevance.py -->

### 4.4 LongMemEval setup and judge protocol [TyMcMan]

Cross-reference summary. The judge is Claude Opus 5.5 at medium effort, run as Claude Code subagents. It uses our prompts and yes/no rule, not the benchmark's, so its scores compare only between our runs. <!-- results.md 2026-11-30 (#37) -->

TODO(TyMcMan):
- ruler against server token counts;
- effort and answer cap per run;
- tiers and background responses;
- how the protocol differs from the benchmark's;
- the audits: 120 of 121 blind regrades agreed (#37), 300 double-graded all agreed (#38);
- Qwen's self-corrections counted as correct.

### 4.5 Statistics [tom05919]

Intervals are 95% bootstrap. Paired comparisons are written as gained / lost. LongMemEval pairs use an exact McNemar test; ProAgentBench pairs use paired bootstrap intervals. Each condition is one run. We say where several tests are unadjusted. <!-- results.md 2026-12-02 Setup; 2026-11-28 -->

---

## 5 No-harness baselines: how much room is there?

- 5.1 **Qwen and GLM on LongMemEval, and the effort study** [TyMcMan]. **Table 3:** `none` / `full` / `evidence` at three efforts, dev and held-out. Main point: room depends on model and effort.
- 5.2 **Kimi and DeepSeek on both benchmarks** [tom05919]. **Table 4:** LongMemEval at three efforts. **Table 5:** ProAgentBench `none` with accuracy, F1, AUROC and false alarms. Say how much room each leaves for a harness.

---

## 6 ProAgentBench results [rsingh135]

- 6.1 **Eviction policies at 400 / 150.** **Table 6:** `none`, `evict-*`, `selfedit`. Primary comparison null. Fresh and in-window results. Optional sanity check: `none` scored 0.602 on the 2026-11-13 pilot, inside the zero-shot range results.md attributes to the benchmark paper (53.7% average, 64.4% best) [CHECK CITATION]. Our samples are not the paper's.
- 6.2 **What the recalled memory looks like.** Habit notes, shared text across labels.
- 6.3 **Trigger memories.** **Table 7.** Worse, and confounded by note length.
- 6.4 **Always-on stream.** **Table 8:** AP, AUROC, precision and recall at 5 and 10 alerts per day. The cooldown caps the scale.
- 6.5 **RAG and KG baselines** [tom05919]. **Table 9:** what each does, how each differs from the paper's version, results at 400 / 150 and 8,000 / 2,000. At 400 tokens RAG is close to recency. TODO(tom05919): rows into results.md first.
- 6.6 **Importance ranking, C against B.** TODO(rsingh135): planned primary comparison of #12, not yet in results.md.
- 6.7 **Concurrent sleep.** TODO(rsingh135): launched 2026-11-30, no results in results.md.

---

## 7 LongMemEval harness results [rsingh135 runs; TyMcMan tables]

- 7.1 **What each addition bought.** **Table 10:** the additions ladder with per-type columns. **Figure 1.**
- 7.2 **Where the best run loses.** **Table 11:** the loss trace. 28 questions lost with the evidence recalled.
- 7.3 **Forgetting: deletion, policy, oracle.** **Table 12. Figure 2.** Also the limit that a single question at the end hides recall-count policies.
- 7.4 **500-session histories.** **Table 13.**
- 7.5 **Effort `medium`.** **Table 14.**
- 7.6 **A second model (GLM-5.3).** TODO(rsingh135, TyMcMan): the numbers are on #46; add them to results.md first.
- 7.7 **What did not help.** Widen, dated and resolve; the note-writing fix that left accuracy unchanged.

**Figure 1: additions ladder.** <!-- results.md 2026-12-02, "What each addition bought"; spec from owner's comment on #9 -->
Bars with 95% CIs: `memory-lru` 0.400, `-archive` 0.600, `-archive-dense` 0.760, `-archive-dense-record` 0.780. Horizontal lines: `full` 0.720 and `evidence` ceiling 0.827. Qwen3.6-35B-A3B, `minimal`, dev 150. Optional: `retrieval-lexical` 0.440 and `retrieval-dense` 0.680 as reference markers.
TODO(tom05919): plain matplotlib, written to `runs/logs/writeup/figures/`.

**Figure 2: forgetting comparison.** <!-- results.md 2026-12-02, "Forgetting: deletion, policy, and an oracle" -->
Bars with 95% CIs: `memory-oldest-dense` 0.373, `memory-lru-dense` 0.387, `memory-lru-dense-oracle` 0.640, `memory-lru-archive-dense-record` 0.780. Optional second panel: evidence noted then dropped (86, 72, 0, 0 of 138).
TODO(tom05919): same style as Figure 1.

---

## 8 Limitations [all, one pass Fri Dec 4]

Seed list. Each owner confirms or cuts.
- One run per condition. LongMemEval harness rows are dev only. The comparison with `full` is unpaired in results.md.
- The harness rows in results.md use one model, Qwen. On GLM (#46) the harness is below `full`.
- The judge and its prompts are ours. Qwen's self-corrections count as correct.
- The LongMemEval held-out 350 has already been answered three times for baselines.
- ProAgentBench decisions are our construction. Chatbot onset is a proxy for needing help. Intent labels are model-mapped and not hand-checked (#5 cut). The 7 users are few, and the 10 held-out users all have under 7 active days.
- The token ruler undercounts Chinese text, so ProAgentBench budgets are looser than nominal.
- LongMemEval asks one question at the end, so recall-count policies cannot be told apart.
- Recall was not reproducible across runs on `mps` (#46).
- Decision effort differs: the harness uses `low`, the explicit-effort baselines do not.

## 9 Cost [all]

**Table 15.** Dollars and tokens per experiment. Sources: results.md 2026-11-28 ($6.26), 2026-11-29 ($12.70), 2026-11-30 #37 (about $28 GLM and $3 Qwen at `minimal`; $47 and $7 at `medium`/`max`), 2026-11-30 #38 ($121.00), 2026-12-02 (about $18). TODO(all): one row per experiment, the same units, and say which rows include smoke tests.

## 10 Conclusion [TODO(all)]

TODO(all): three or four sentences. No new numbers.

---

## Appendices

- A **Prompts.** Decision prompt variants (`v1`, `calibrated`, `evidence`), answer prompt, note-writing prompts [rsingh135]; judge prompt [TyMcMan].
- B **Use of the held-out LongMemEval split.** The disclosure from results.md 2026-11-30 [TyMcMan].
- C **Reproducibility.** Decision-set and question-set fingerprints, commits per result, response cache, cost log [all].
- D **Data handling.** Public-repo rules: aggregate numbers only, no queries or window titles [all].

---

## References (short form; TODO(tom05919): full entries)

- Hinton et al. 1995. The wake-sleep algorithm.
- Horvitz 1999. Principles of mixed-initiative user interfaces.
- Lewis et al. 2020. Retrieval-augmented generation.
- Liu et al. 2023. Lost in the Middle.
- Maharana et al. 2024. LoCoMo.
- McClelland et al. 1995. Complementary learning systems.
- Packer et al. 2023. MemGPT.
- Park et al. 2023. Generative Agents.
- Reimers and Gurevych 2019. Sentence-BERT.
- Wu et al. 2024. LongMemEval.
- Zheng et al. 2023. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena.
- [CHECK CITATION] A-MEM.
- [CHECK CITATION] Mem0.
- [CHECK CITATION] MemoryBank.
- [CHECK CITATION] ProAgentBench (arXiv 2602.04482).
- [CHECK CITATION] Proactive Agent.
- [CHECK CITATION] Sleep-time compute.
