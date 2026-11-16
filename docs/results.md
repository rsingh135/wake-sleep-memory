# Results log

Aggregate numbers only. Per-decision records live in `runs/` (gitignored: they contain
dataset text). Add a dated entry per experiment; keep older entries for comparison.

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
