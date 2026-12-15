# Optical memory: what was built, what it showed, what was decided

A handoff note for whoever picks this up next. Numbers are in `docs/results.md` (entries
dated 2026-12-05 to 2026-12-09); this file says what they add up to and why each choice was
made. Status as of 2026-12-09: **the experiment is finished and the idea is parked.** It
helps one model of three, and not for the reason it was built for.

## The idea

The LongMemEval harness (`memory-lru-archive-dense-record`) answers from 2,000 tokens of
recall: notes, then quotes from the raw conversations ranked by dense retrieval. Vision
models bill an image by its pixels, and small text in an image costs fewer tokens than the
same text as text. So send the quotes as images of text, and the same budget holds more
quotes. The budget counts what the model bills, so the comparison with text stays fair.

## What exists in the code

| Piece | Where |
|---|---|
| Rendering text to PNG pages (Verdana, 1,024 px wide) | `harness/optical.py` |
| Images, captions and text after them in a request | `harness/llm.py` (OpenAI-compatible endpoints only) |
| How a condition draws its quotes (`QuoteImages`) and the conditions | `longmemeval/conditions.py` |
| Building the prompt with images | `longmemeval/run.py`, `build_optical_prompt` |
| Answers at one effort from notes written at another | `--note-effort` in `longmemeval/run.py` |
| Readback test (can a model read the images, at what cost) | `scripts/optical_kill_test.py` |
| Billing calibration for a model | `scripts/optical_calibrate.py` |
| A second draw of a run's answers | `scripts/rerun_answers.py` |
| Paper figures | `scripts/optical_figures.py` |

The conditions, all on top of `memory-lru-archive-dense-record`:

- `-optical`: every quote as an image; the saving buys more quotes.
- `-optical-same`: the same quotes the text harness shows, as images (fewer input tokens).
- `-optical-head`: the best-ranked quotes stay text (40% of the room for quotes), the rest
  are drawn one image per day with the date as a text caption, and the prompt says to read
  the images exactly. This is the one that did best.
- `-optical-head-no-text`, `-no-days`, `-no-line`: that condition minus one part.
- `-optical-head-deepseek` (14 px, 6 images), `-optical-head-kimi` (8 px): the same condition
  at the font size each model reads and the number of images it takes.
- `-optical-same-worked`, `-optical-head-worked`: with a prompt line asking for the working.
  Kept only as an ablation (see decisions).

## Per-model facts (measured on the endpoint we use)

| Model | Smallest font it reads back | Images per request | Billed per token of text drawn, by-day layout | Budget charge |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | Verdana 12 px | 8 | 0.60 | 0.62 |
| DeepSeek-V4.1-Flash | Verdana 14 px | 6 | 0.65 | 0.68 |
| Kimi-K3.1-Pro | Verdana 8 px | 8 | 0.47 | 0.50 |
| GLM-5.3 | takes no images | | | |

Qwen bills one token per 32x32 pixels plus about 2 per image. DeepSeek and Kimi bill small
images at more than their share of pixels, so an image per day costs them more. A new model
needs the readback test and then the calibration script before it gets a condition.

## What it showed

All on LongMemEval variant `s`, 2,000 / 2,000 tokens, graded by Opus 5.5.

1. **Without reasoning, images hurt Qwen.** At effort `minimal` every optical arm is at or
   below text (0.740 to 0.773 against 0.780). Qwen answers tersely from images, skips date
   arithmetic and guesses where it should abstain.
2. **With reasoning, `-optical-head` beats text on Qwen.** Dev 0.860 twice against 0.813
   twice (+4.7 points, p 0.09 and 0.14). Held-out 0.871 twice against 0.851 and 0.843
   (+2.4 points averaged, interval reaching zero).
3. **No single part carries it.** Each ablation lands between text and the whole condition.
4. **It does not carry to other models.** DeepSeek ties at both efforts (0.853 / 0.853,
   0.880 / 0.887); Kimi ties (0.907 against 0.920 and 0.913).
5. **The gain is not from quoting more evidence.** On all three models the image tail quotes
   about 10% more labelled evidence turns. On Qwen the questions where it did so are a wash;
   the gain is on questions where both arms quoted the same evidence. Qwen's accuracy when
   all evidence is quoted goes from 0.82 to about 0.90; DeepSeek and Kimi are already at
   0.93 and 0.96 from text. Qwen also reasons about a fifth longer with images. Likeliest
   reading: the layout makes Qwen think longer and use what it has better. Not shown
   directly.
6. **It is not cheaper with reasoning.** Qwen's longer reasoning makes a question about 15%
   dearer than text.
7. **Side finding, the solid one:** answering with reasoning from notes written without it
   is worth 4 to 5 points held-out on Qwen (p 0.008 and 0.034), the same direction on
   DeepSeek dev (+3.3, not significant on 150). Effort `high` behaves as `medium` on Qwen.

## Decisions, and why

- **Budget counts billed tokens, not ruler tokens.** Otherwise images would get a larger
  budget for free.
- **Dates stay text.** Readback fails on dates first; hence the caption per day and the
  notes never being drawn.
- **Each model gets the font it passed the readback bar at** (at least 2x fewer tokens, at
  least 95% of text accuracy, set before the runs). The cross-model comparison is therefore
  "the condition as each model can take it", not identical pixels.
- **The show-your-work prompt line was rejected** as a harness change: it is shaped to the
  benchmark's questions. Its runs are reported as an ablation only.
- **Dev for choosing, held-out once per claim.** Held-out was used for `-optical-head`
  against text with reasoning, two draws each. The averaged-draws comparison was chosen
  after seeing three of the four runs, and the second text draw is the `high` run; both are
  stated wherever the number is.
- **Parked, not merged into the main harness.** One model of three, a borderline held-out
  interval, and a mechanism that is not the one intended. For the paper it is a reported
  experiment: what delivering recall as images does and does not buy.

## Open questions nobody has run

- Does making Qwen reason longer on the text prompt close the gap? That would settle
  finding 5. Qwen's effort levels are on or off here, so it needs another lever.
- The text head and by-day layout without any images (plain text, same structure).
- DeepSeek and Kimi on the held-out set, and a second optical draw for each.
- Blur by age (old memories at lower resolution), the original forgetting idea. Never built.

## Reproducing

```bash
uv run --extra optical --extra embed python -m longmemeval.run \
    --condition memory-lru-archive-dense-record-optical-head --variant s \
    --model Qwen/Qwen3.6-35B-A3B --effort medium \
    --history-budget 2000 --store-budget 2000 --workers 8 --name <run name>
```

Add `--split test --final --note-effort minimal` for the held-out run. DeepSeek and Kimi
ran on tier `asap` (`HARNESS_OPENAI_SERVICE_TIER=asap`), Qwen on `flex`. Grading is
`longmemeval.judge_external` (export, grade, score). Each results entry gives its own cost;
the project's total spend stood near $370 of a $400 cap on 2026-12-09.
