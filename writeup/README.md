# Write-up drafts (#13)

One markdown file per section, so every number can be checked against `docs/results.md` in review. Every table has an HTML comment naming its source entry. `TODO(owner)` marks gaps.

| File | Sections | Owner |
|---|---|---|
| `00-skeleton.md` | Paper skeleton; draft intro, related work, benchmarks and setup | tom05919 (drafted for him) |
| `longmemeval-tymcman.md` | LongMemEval setup, judge protocol, Qwen/GLM baselines, effort study, harness results table | TyMcMan |
| `baselines-tom.md` | Kimi/DeepSeek baselines, RAG and KG baselines, cost and limitation inputs | tom05919 (drafted for him) |
| `figures/` | Figure 1, the additions ladder, and Figure 2, the forgetting comparison, with the script that makes them | tom05919 (drafted for him) |

- **Sources.** Numbers for the LongMemEval harness come from the top entry of `docs/results.md` on `harness/recall-loop`, which is not merged yet, and from the GLM runs reported on #46.
- **Remake the figures with:** `uv run --with matplotlib python writeup/figures/make_figures.py`. The script reads nothing; its numbers are in a dict at the top.
