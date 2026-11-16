# Results log

Aggregate numbers only. Per-decision records live in `runs/` (gitignored: they contain
dataset text). Add a dated entry per experiment; keep older entries for comparison.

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
