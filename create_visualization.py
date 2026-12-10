"""
Two slide figures from results_per_query.csv.

  pip install matplotlib pandas
  python make_figures.py     (after: python search_and_judge.py summary)
"""
import textwrap

import matplotlib.pyplot as plt
import pandas as pd

REPS = ["R1 title+desc", "R2 +columns", "R3 +sample rows", "R4 +notebooks"]
LABELS = ["Title +\ndescription", "+ Columns", "+ Sample rows", "+ Notebooks"]
ADDED = ["columns", "sample rows", "notebooks"]
COLORS = {"BM25": "#2a78d6", "Dense": "#eb6834"}
GAIN, LOSS = "#2a78d6", "#e34948"

plt.rcParams.update({"font.size": 14, "axes.spines.top": False,
                     "axes.spines.right": False})
df = pd.read_csv("results_per_query.csv")


def overall():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.38
    for i, (name, color) in enumerate(COLORS.items()):
        values = [df[f"full: {name} | {r}"].mean() for r in REPS]
        x = [j + (i - 0.5) * width for j in range(len(REPS))]
        bars = ax.bar(x, values, width, color=color, label=name,
                      edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=12)
    ax.set_xticks(range(len(REPS)), LABELS)
    ax.set_ylim(0, 1)  # bars start at zero so small gaps look small
    ax.set_ylabel("Mean nDCG@10")
    ax.set_title(f"Retrieval quality by representation ({len(df)} queries)",
                 loc="left", pad=35)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    fig.tight_layout()
    fig.savefig("fig_overall.png", dpi=200)


def changes(n=3):
    """Largest gains and losses from adding one field."""
    rows = []
    for name in COLORS:
        for before, after, field in zip(REPS, REPS[1:], ADDED):
            delta = df[f"full: {name} | {after}"] - df[f"full: {name} | {before}"]
            for query, d in zip(df["query"], delta):
                label = textwrap.shorten(query, 42, placeholder="...")
                rows.append((d, f"{label}\n{name}, added {field}"))
    rows.sort()
    picked = rows[:n] + rows[-n:]  # biggest gain ends up on top

    fig, ax = plt.subplots(figsize=(10, 5.5))
    values = [d for d, _ in picked]
    bars = ax.barh(range(len(picked)), values, 0.65,
                   color=[GAIN if d > 0 else LOSS for d in values])
    ax.bar_label(bars, fmt="%+.2f", padding=4, fontsize=12)
    ax.set_yticks(range(len(picked)), [t for _, t in picked], fontsize=11)
    ax.axvline(0, color="#555555", linewidth=1)
    limit = max(abs(d) for d in values) * 1.25
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Change in nDCG@10")
    fig.suptitle("Largest per-query gains and losses from one added field",
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig("fig_query_changes.png", dpi=200)


overall()
changes()
print("Wrote fig_overall.png and fig_query_changes.png")