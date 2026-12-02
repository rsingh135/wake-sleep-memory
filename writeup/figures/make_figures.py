"""Write-up figures: the additions ladder and the forgetting comparison.

Run from anywhere (matplotlib is not a project dependency):

    uv run --with matplotlib python runs/logs/writeup/figures/make_figures.py

Writes additions_ladder.{png,pdf} and forgetting.{png,pdf} next to this file.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

# ---------------------------------------------------------------------------
# Source numbers.
# Copied by hand from docs/results.md on branch harness/recall-loop, entry
#   "2026-12-02: memory harness on LongMemEval, Qwen3.6-35B-A3B at `minimal` (dev)"
# Dev split, 150 questions (set 160d15d13ba2). Each value is
#   (accuracy, 95% bootstrap low, 95% bootstrap high).
# ---------------------------------------------------------------------------
RESULTS_2026_12_02_QWEN36_MINIMAL_DEV = {
    # Setup section, "Baselines from #37 on the same questions" (unpaired).
    "full": (0.720, 0.647, 0.787),
    "evidence": (0.827, 0.767, 0.887),
    # Table "What each addition bought".
    "memory-lru": (0.400, 0.320, 0.480),
    "memory-lru-archive": (0.600, 0.527, 0.680),
    "memory-lru-archive-dense": (0.760, 0.687, 0.827),
    "memory-lru-archive-dense-record": (0.780, 0.713, 0.847),
    # Table "Forgetting: deletion, policy, and an oracle".
    "memory-oldest-dense": (0.373, 0.300, 0.453),
    "memory-lru-dense": (0.387, 0.307, 0.467),
    "memory-lru-dense-oracle": (0.640, 0.560, 0.713),
}
RESULTS = RESULTS_2026_12_02_QWEN36_MINIMAL_DEV

# (condition, x label), in plotting order.
ADDITIONS_LADDER_BARS = [
    ("memory-lru", "notes only"),
    ("memory-lru-archive", "+ archive\n+ quotes"),
    ("memory-lru-archive-dense", "+ dense\nrecall"),
    ("memory-lru-archive-dense-record", "+ quote\nrecord"),
]
# (condition, line label) for horizontal reference lines.
ADDITIONS_LADDER_REFERENCES = [
    ("full", "full history"),
    ("evidence", "evidence ceiling"),
]
FORGETTING_BARS = [
    ("memory-oldest-dense", "delete\noldest"),
    ("memory-lru-dense", "delete\nLRU"),
    ("memory-lru-dense-oracle", "oracle\neviction"),
    ("memory-lru-archive-dense-record", "demote +\nquote record"),
]

ADDITIONS_LADDER_STEM = "additions_ladder"
FORGETTING_STEM = "forgetting"
OUTPUT_FORMATS = ("png", "pdf")
OUT_DIR = Path(__file__).resolve().parent

# Layout: half of a ~7 in text width, fixed margins so both figures share
# identical axes geometry when set side by side.
FIG_SIZE_IN = (3.4, 2.7)
DPI = 200
MARGINS = {"left": 0.17, "right": 0.98, "bottom": 0.155, "top": 0.97}
FONT_SIZE_PT = 8
LABEL_FONT_SIZE_PT = 7.5
Y_LABEL = "Accuracy (dev 150, Qwen3.6, minimal)"
Y_LIMITS = (0.0, 1.0)
Y_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
BAR_WIDTH = 0.58
X_PAD = 0.55  # data units left of the first bar and right of the last
VALUE_LABEL_Y = 0.025  # values sit inside the bar at its base, clear of the CI whiskers
REFERENCE_LABEL_GAP = 0.012  # reference-line label sits this far above its line
ERROR_CAP_SIZE_PT = 3
ERROR_LINE_WIDTH_PT = 1.0
REFERENCE_LINE_WIDTH_PT = 1.2
REFERENCE_DASHES = (0, (4, 2))
AXIS_LINE_WIDTH_PT = 0.8

# Colors. Bars are one neutral gray; reference lines one muted steel blue
# (different lightness and hue from the gray, so they stay apart under
# protan/deutan/tritan simulation, and every line also carries a text label).
BAR_COLOR = "#77756f"  # white value text on it: 4.6:1
REFERENCE_COLOR = "#2b5f94"
INK = "#0b0b0b"  # error bars
SECONDARY_INK = "#52514e"  # tick labels, axis label, reference-line labels
AXIS_COLOR = "#898781"
VALUE_TEXT_COLOR = "#ffffff"
SURFACE_COLOR = "#ffffff"

# z-order: reference lines behind bars, whiskers and labels in front.
Z_REFERENCE = 1
Z_BAR = 2
Z_ERROR = 3
Z_TEXT = 4


def interval(condition):
    """Return (accuracy, low, high) for a condition, checking the interval is well formed."""
    if condition not in RESULTS:
        raise KeyError(f"no result recorded for condition {condition!r}")
    accuracy, low, high = RESULTS[condition]
    if not (0.0 <= low <= accuracy <= high <= 1.0):
        raise ValueError(
            f"{condition}: expected 0 <= low <= accuracy <= high <= 1, "
            f"got {accuracy} [{low}, {high}]"
        )
    return accuracy, low, high


def print_numbers(title, bars, references=()):
    """Print every number a figure will plot, so the run log can be checked against the entry."""
    print(f"\n{title}")
    print(f"  {'role':<9} {'label':<18} {'condition':<33} {'acc':>5}  95% interval")
    for role, rows in (("bar", bars), ("reference", references)):
        for condition, label in rows:
            accuracy, low, high = interval(condition)
            flat_label = label.replace("\n", " ")
            print(
                f"  {role:<9} {flat_label:<18} {condition:<33} "
                f"{accuracy:.3f}  [{low:.3f}, {high:.3f}]"
            )


def style_axes(ax):
    """Plain axes: left and bottom spines only, no grid, y fixed to 0..1."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
        ax.spines[side].set_linewidth(AXIS_LINE_WIDTH_PT)
    ax.set_ylim(*Y_LIMITS)
    ax.set_yticks(Y_TICKS, [f"{tick:.1f}" for tick in Y_TICKS])
    ax.set_ylabel(Y_LABEL, color=SECONDARY_INK)
    ax.tick_params(axis="y", colors=AXIS_COLOR, labelcolor=SECONDARY_INK, width=AXIS_LINE_WIDTH_PT)
    ax.tick_params(axis="x", length=0, labelcolor=SECONDARY_INK)


def draw_bars(ax, bars):
    """Bars with asymmetric 95% whiskers and the accuracy printed at each bar's base."""
    positions = list(range(len(bars)))
    accuracies, below, above = [], [], []
    for condition, _ in bars:
        accuracy, low, high = interval(condition)
        accuracies.append(accuracy)
        below.append(accuracy - low)
        above.append(high - accuracy)
    ax.bar(positions, accuracies, width=BAR_WIDTH, color=BAR_COLOR, zorder=Z_BAR)
    ax.errorbar(
        positions,
        accuracies,
        yerr=[below, above],
        fmt="none",
        ecolor=INK,
        elinewidth=ERROR_LINE_WIDTH_PT,
        capsize=ERROR_CAP_SIZE_PT,
        capthick=ERROR_LINE_WIDTH_PT,
        zorder=Z_ERROR,
    )
    for position, accuracy in zip(positions, accuracies):
        ax.text(
            position,
            VALUE_LABEL_Y,
            f"{accuracy:.3f}",
            ha="center",
            va="bottom",
            color=VALUE_TEXT_COLOR,
            fontsize=LABEL_FONT_SIZE_PT,
            zorder=Z_TEXT,
        )
    ax.set_xticks(positions, [label for _, label in bars])
    ax.set_xlim(-X_PAD, len(bars) - 1 + X_PAD)


def draw_references(ax, references):
    """Dashed horizontal lines, each labelled directly above its left end."""
    left_edge = ax.get_xlim()[0]
    for condition, label in references:
        accuracy, _, _ = interval(condition)
        ax.axhline(
            accuracy,
            color=REFERENCE_COLOR,
            linewidth=REFERENCE_LINE_WIDTH_PT,
            linestyle=REFERENCE_DASHES,
            zorder=Z_REFERENCE,
        )
        ax.text(
            left_edge + 0.05,
            accuracy + REFERENCE_LABEL_GAP,
            f"{label} {accuracy:.3f}",
            ha="left",
            va="bottom",
            color=SECONDARY_INK,
            fontsize=LABEL_FONT_SIZE_PT,
            zorder=Z_TEXT,
        )


def make_figure(stem, bars, references=()):
    """Draw one bar figure and save it in every output format; returns the written paths."""
    fig, ax = plt.subplots(figsize=FIG_SIZE_IN)
    fig.patch.set_facecolor(SURFACE_COLOR)
    ax.set_facecolor(SURFACE_COLOR)
    fig.subplots_adjust(**MARGINS)
    style_axes(ax)
    draw_bars(ax, bars)
    draw_references(ax, references)
    paths = []
    try:
        for fmt in OUTPUT_FORMATS:
            path = OUT_DIR / f"{stem}.{fmt}"
            fig.savefig(path, dpi=DPI, facecolor=SURFACE_COLOR)
            paths.append(path)
    finally:
        plt.close(fig)
    return paths


def main():
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE_PT,
            "pdf.fonttype": 42,  # embed TrueType so text stays editable in the PDF
            "ps.fonttype": 42,
        }
    )
    figures = [
        ("Figure: additions ladder", ADDITIONS_LADDER_STEM, ADDITIONS_LADDER_BARS, ADDITIONS_LADDER_REFERENCES),
        ("Figure: forgetting comparison", FORGETTING_STEM, FORGETTING_BARS, ()),
    ]
    for title, stem, bars, references in figures:
        print_numbers(title, bars, references)
        for path in make_figure(stem, bars, references):
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
