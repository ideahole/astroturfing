"""The price-fidelity frontier figure (Figure 1), from rq10e_results.json.

Each estimator has its own colour and marker shape, so points that nearly
coincide stay separable in greyscale; labels sit in empty plot area.

Usage:  python make_figure_frontier.py     (run inside results/)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E = json.load(open(os.path.join(HERE, "rq10e_results.json"), encoding="utf-8"))["up"]

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "font.family": "sans-serif",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.bbox": "tight",
})
STYLE = {   # key: (colour, marker, label)
    "mean": ("#2a78d6", "o", "arithmetic mean"),
    "mean + detector a=0.01": ("#4f86c6", "x", "detector + mean"),
    "median": ("#4a3aa7", "s", "median"),
    "trimmed_mean": ("#6a5fb8", "D", "trimmed mean"),
    "capped_price cap=1": ("#0f7b4f", "h", "capped weight"),
    "schweppe b=5": ("#2f9d6f", "v", "Schweppe b=5"),
    "schweppe b=1": ("#1baf7a", "^", "Schweppe b=1"),
    "schweppe b=0.5": ("#13865d", "<", "Schweppe b=0.5"),
    "mallows b=0.8": ("#c2410c", "P", "Mallows b=0.8"),
    "mallows b=0.4": ("#d9772f", "*", "Mallows b=0.4"),
    "price_weighted_mean": ("#eb6834", "p", "price-weighted"),
    "threshold (established+)": ("#6b6b68", "d", "threshold"),
}

# ---------------- Figure 2: price-fidelity frontier ----------------
fig, ax = plt.subplots(figsize=(3.33, 2.5))
ax.grid(True, color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
# label position in data coordinates; an arrow is drawn for the crowded points
place = {"mean": ((0.118, 1.55), False), "mean + detector a=0.01": ((0.118, 3.6), False),
         "median": ((0.245, 3.4), False), "trimmed_mean": ((0.236, 1.42), False),
         "capped_price cap=1": ((0.112, 95), True), "schweppe b=5": ((0.146, 8.0), False),
         "schweppe b=1": ((0.162, 26), False), "schweppe b=0.5": ((0.178, 45), False),
         "price_weighted_mean": ((0.205, 470), True), "mallows b=0.8": ((0.205, 150), True),
         "mallows b=0.4": ((0.245, 600), True),
         "threshold (established+)": ((0.182, 118), True)}
for key, (col, mk, lab) in STYLE.items():
    e = E[key]
    if not e["all_finite"]:
        continue
    x, y = e["mae_mean"], e["price_mean"]
    big = key in ("mallows b=0.8",)
    if mk == "*":      # hollow and larger, so the marker under it stays visible
        ax.scatter([x], [y], s=110, marker=mk, facecolors="none", edgecolors=col,
                   linewidths=0.9, zorder=5)
    else:
        ax.scatter([x], [y], s=26 + (10 if big else 0), color=col, marker=mk,
                   zorder=4 if big else 3,
                   edgecolor="white" if mk not in "x+" else None, linewidth=0.5)
    (tx, ty), arrow = place[key]
    ax.annotate(lab, (x, y), xytext=(tx, ty), textcoords="data", color=col,
                fontsize=6.2, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=col, linewidth=0.5,
                                shrinkA=1, shrinkB=3) if arrow else None)
ax.set_yscale("log")
ax.set_xlim(0.095, 0.315); ax.set_ylim(1.2, 900)
ax.set_xlabel("estimation error with no attack (MAE, stars)")
ax.set_ylabel("exact price of +0.3 stars (USD)")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"fig_frontier.{ext}"), pad_inches=0.02)
plt.close(fig)
print("wrote fig_frontier.{pdf,png}")
