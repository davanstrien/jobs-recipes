# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "matplotlib"]
# ///
"""Yearly share of each paper type from scored abstracts. Writes the CSV table and two PNGs.

    uv run distil-decision-model/chart.py scores.parquet reports/
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ACCENT, GRAY, INK, MUTED = "#2b5d8a", "#9a9a9a", "#222222", "#6b6b6b"
DEFAULT_NAMES = {
    "method": "New method",
    "empirical": "Empirical study",
    "benchmark_dataset": "Benchmark or dataset",
    "software": "Software or tool",
    "theory": "Theory",
    "survey": "Survey",
    "position": "Position paper",
    "other": "Other (theses, notes)",
}
DEFAULT_CHANGES = {"benchmark_dataset", "theory", "empirical", "method", "survey"}
DEFAULT_ORDER = ["method", "theory", "empirical", "benchmark_dataset", "survey", "software", "position", "other"]


def fmt_count(n: int) -> str:
    return f"{n / 1000:.0f}k" if n >= 10_000 else f"{n:,}"


def pct(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v * 100, 1):g}%"))


ap = argparse.ArgumentParser()
ap.add_argument("src", help="scored Parquet file with year and label columns")
ap.add_argument("out", type=Path, help="output directory for CSV and PNGs")
ap.add_argument("--min-year", type=int, default=2005, help="first year to plot (falls back to data min if newer)")
ap.add_argument("--highlight", default="benchmark_dataset", help="label for the single-series chart")
ap.add_argument("--partial-year-note", default="", help="optional note for final partial year, e.g. 'Jan-Aug'")
a = ap.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
d = pd.read_parquet(a.src, columns=["year", "label"]).dropna(subset=["year", "label"])
d["year"] = d["year"].astype(int)
assert len(d) > 0, f"no scored rows with year and label in {a.src}"

share_all = pd.crosstab(d["year"], d["label"], normalize="index")
counts = d.groupby("year").size().rename("n")
share_all.join(counts).round(4).to_csv(a.out / "cs_paper_type_share_by_year.csv")

# Determine label order: use paper-type defaults when those labels are present, else sort by overall share
observed = list(share_all.columns)
if set(observed).issubset(DEFAULT_ORDER):
    order = DEFAULT_ORDER
else:
    order = list(d["label"].value_counts().index)
share_all = share_all.reindex(columns=order, fill_value=0.0)

share = share_all[share_all.index >= a.min_year]
if share.empty:
    share = share_all

first_y = int(share.index.min())
last_y = int(share.index.max())
total_n = int(counts.loc[share.index].sum())
count_str = fmt_count(total_n)
star = "*" if a.partial_year_note else ""
partial_caption = f" *{last_y} = {a.partial_year_note}." if a.partial_year_note else ""

mid_y = (first_y + last_y) // 2
xticks = sorted({first_y, mid_y, last_y}) if last_y - first_y >= 4 else sorted({first_y, last_y})
xticklabels = [f"{y}{star}" if y == last_y else str(y) for y in xticks]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

# A: small multiples, own y-range from zero
ncols = min(4, len(order))
nrows = math.ceil(len(order) / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.8 * nrows), sharex=True, squeeze=False)
for ax, k in zip(axes.flat, order):
    s = share[k]
    color = ACCENT if (k in DEFAULT_CHANGES or not set(observed).issubset(DEFAULT_ORDER)) else GRAY
    ax.plot(s.index, s.values, color=color, lw=2)
    ax.set_ylim(0, max(float(s.max()) * 1.25, 0.02))
    ax.set_title(DEFAULT_NAMES.get(k, k), loc="left", fontsize=10.5, color=INK)
    ax.annotate(
        f"{s.loc[first_y] * 100:.1f}%",
        (first_y, s.loc[first_y]),
        textcoords="offset points",
        xytext=(6, 6),
        ha="left",
        fontsize=8.5,
        color=INK,
    )
    if last_y != first_y:
        ax.annotate(
            f"{s.loc[last_y] * 100:.1f}%",
            (last_y, s.loc[last_y]),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8.5,
            color=INK,
        )
        ax.plot([first_y, last_y], [s.loc[first_y], s.loc[last_y]], "o", ms=3.5, color=color)
    else:
        ax.plot([first_y], [s.loc[first_y]], "o", ms=3.5, color=color)
    if k == "survey" and 2025 in s.index and last_y >= 2026:
        ax.annotate(
            "arXiv CS stops taking\nunreviewed surveys,\nOct 2025",
            (2025.6, s.loc[last_y]),
            textcoords="offset points",
            xytext=(-10, -22),
            ha="right",
            va="center",
            fontsize=7.5,
            color=MUTED,
        )
    pct(ax)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
for ax in list(axes.flat)[len(order):]:
    ax.axis("off")

fig.suptitle("What cs.* arXiv papers contribute, share per year", x=0.01, ha="left", fontsize=13, color=INK)
fig.text(
    0.01,
    0.005,
    f"Labels: distilled student classifier, {count_str} scored abstracts ({first_y}-{last_y}).{partial_caption} "
    "Each panel has its own y-axis, starting at zero.",
    fontsize=8,
    color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(a.out / "fig_cs_paper_type_small_multiples.png", dpi=200)
plt.close(fig)

# B: highlighted single label
highlight = a.highlight if a.highlight in share.columns else order[0]
anchor_y = 2010 if 2010 in share.index else first_y
fig, ax = plt.subplots(figsize=(7, 4.2))
s = share[highlight]
ax.plot(s.index, s.values, color=ACCENT, lw=2.2)
pts = sorted({anchor_y, last_y})
ax.plot(pts, [s.loc[y] for y in pts], "o", ms=4, color=ACCENT)

last_val = float(s.loc[last_y])
if last_val > 0:
    inv_note = f"\n(about 1 in {round(1 / last_val)})"
else:
    inv_note = ""
ax.annotate(
    f"{last_val * 100:.1f}% in {last_y}{star}{inv_note}",
    (last_y, last_val),
    textcoords="offset points",
    xytext=(-6, 4),
    ha="right",
    va="bottom",
    fontsize=10,
    color=INK,
)
if anchor_y != last_y:
    ax.annotate(
        f"{s.loc[anchor_y] * 100:.1f}% in {anchor_y}",
        (anchor_y, s.loc[anchor_y]),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=10,
        color=INK,
    )
ax.set_ylim(0, max(float(s.max()) * 1.3, 0.02))
pct(ax)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
label_title = DEFAULT_NAMES.get(highlight, highlight).lower()
if highlight == "benchmark_dataset":
    ax.set_title("cs.* arXiv papers whose main contribution is a benchmark or dataset", loc="left", fontsize=11.5, color=INK)
else:
    ax.set_title(f"cs.* arXiv papers classified as: {label_title}", loc="left", fontsize=11.5, color=INK)
fig.text(
    0.01,
    0.01,
    f"Labels from a distilled student classifier, {count_str} scored abstracts ({first_y}-{last_y}).{partial_caption}",
    fontsize=8,
    color=MUTED,
)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(a.out / "fig_cs_benchmark_dataset_share.png", dpi=200)
plt.close(fig)

summary_years = [y for y in sorted({first_y, 2015, 2025, last_y}) if y in share.index]
print(share.round(3).loc[summary_years].to_string())
