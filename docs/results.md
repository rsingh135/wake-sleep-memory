# Results log

Aggregate numbers only. Per-decision records live in `runs/` (gitignored: they contain
dataset text). Add a dated entry per experiment; keep older entries for comparison.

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
