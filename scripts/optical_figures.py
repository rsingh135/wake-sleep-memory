"""Paper figures for the optical-memory results on Qwen, from the runs' scores.json (aggregate
numbers only), written as PDF and PNG.

    uv run --with matplotlib python scripts/optical_figures.py runs <output directory>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
BLUE, RED, GREY, DARK = "#0F4D92", "#B64342", "#767676", "#272727"
plt.rcParams.update(
    {
        "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 15,
        "axes.linewidth": 2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
DEV = "lme-memory-lru-archive-dense-record"
TEST = "lme-test350-memory-lru-archive-dense-record"


def score(run: str, key: str = "overall", sub: str | None = None) -> tuple[float, float, float]:
    s = json.loads((RUNS / run / "scores.json").read_text())
    s = s[key][sub] if sub else s[key]
    return 100 * s["accuracy"], 100 * s["low"], 100 * s["high"]


def rows(ax, items, title):
    """items: (label, [runs], colour). Each run is a dot with its interval; draws are offset."""
    for y, (_, runs, colour) in enumerate(reversed(items)):
        for k, run in enumerate(runs):
            acc, low, high = score(run)
            dy = (k - (len(runs) - 1) / 2) * 0.24
            ax.plot(
                [low, high], [y + dy] * 2, color=colour, lw=2.5, alpha=0.45, solid_capstyle="round"
            )
            ax.plot(acc, y + dy, "o", ms=11, color=colour, mec="white", mew=2)
            ax.text(high + 0.6, y + dy, f"{acc:.1f}", va="center", fontsize=13, color=DARK)
    ax.set_yticks(range(len(items)), [i[0] for i in reversed(items)])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_title(title, fontsize=15, loc="left", pad=10)
    ax.grid(axis="x", color="#CFCECE", lw=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, axis="y")


def main_figure(heldout_optical: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharex=True)
    rows(
        axes[0],
        [
            (
                "Text, no reasoning",
                [f"{DEV}-s2000-qwen-minimal", f"{DEV}-s2000-qwen-minimal-rerun"],
                GREY,
            ),
            (
                "Text, reasoning",
                [f"{DEV}-v2-s2000-qwen-medium", f"{DEV}-s2000-qwen-medium-rerun"],
                BLUE,
            ),
            (
                "Text head + image tail,\nreasoning",
                [
                    f"{DEV}-optical-head-s2000-qwen-medium",
                    f"{DEV}-optical-head-s2000-qwen-medium-rerun",
                ],
                RED,
            ),
        ],
        "Dev (150 questions)",
    )
    rows(
        axes[1],
        [
            ("Text, no reasoning", [f"{TEST}-qwen-minimal"], GREY),
            (
                "Text, reasoning",
                [f"{TEST}-qwen-medium-notes-minimal", f"{TEST}-qwen-high-notes-minimal"],
                BLUE,
            ),
            ("Text head + image tail,\nreasoning", heldout_optical, RED),
        ],
        "Held-out (350 questions)",
    )
    axes[1].tick_params(labelleft=False)
    for ax in axes:
        ax.set_xlim(66, 96)
        ax.set_xlabel("Accuracy (%), 95% interval")
    fig.tight_layout(pad=1)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"optical_main.{ext}", dpi=300)


def ablation_figure():
    items = [
        ("Text harness", f"{DEV}-s2000-qwen-medium-rerun", BLUE),
        ("No image per day", f"{DEV}-optical-head-no-days-s2000-qwen-medium", "#E9A6A1"),
        ("No text head", f"{DEV}-optical-head-no-text-s2000-qwen-medium", "#E9A6A1"),
        ("No reading line", f"{DEV}-optical-head-no-line-s2000-qwen-medium", "#E9A6A1"),
        ("Full: text head\n+ image tail", f"{DEV}-optical-head-s2000-qwen-medium", RED),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (key, sub, title) in zip(
        axes,
        (
            ("overall", None, "All questions (150)"),
            ("by_type", "temporal-reasoning", "Temporal questions (40)"),
        ),
        strict=True,
    ):
        for x, (_, run, colour) in enumerate(items):
            acc, low, high = score(run, key, sub)
            ax.bar(x, acc, width=0.62, color=colour, edgecolor=DARK, lw=1.5)
            ax.plot([x, x], [low, high], color=DARK, lw=1.5)
            ax.text(x + 0.08, acc + 0.8, f"{acc:.1f}", ha="left", fontsize=13)
        ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=12)
        ax.set_ylim(50, 100)
        ax.set_title(title, fontsize=15, loc="left", pad=10)
        ax.tick_params(length=0, axis="x")
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout(pad=1)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"optical_ablation.{ext}", dpi=300)


OUT.mkdir(parents=True, exist_ok=True)
main_figure(
    [
        r
        for r in (
            f"{TEST}-optical-head-qwen-medium-notes-minimal",
            f"{TEST}-optical-head-qwen-medium-notes-minimal-rerun",
        )
        if (RUNS / r / "scores.json").exists()
    ]
)
ablation_figure()
