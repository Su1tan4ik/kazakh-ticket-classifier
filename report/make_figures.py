"""Figures for the report and slides. Numbers come from results/final/*.csv and
report/eval/eval_feedback.py (run 2026-11-25)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a79f"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grouped(ax, cats, a, b, la, lb, ca, cb, fmt, ymax):
    x = range(len(cats))
    w = 0.38
    for off, vals, c, lab in ((-w / 2 - 0.01, a, ca, la), (w / 2 + 0.01, b, cb, lb)):
        bars = ax.bar([i + off for i in x], vals, w, color=c, label=lab, zorder=2)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + ymax * 0.015, fmt(v), ha="center",
                    va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, ymax)
    style(ax)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)


# 1. synthetic vs real macro-F1 per condition (Linear SVM, results/final/results.csv)
conds = ["OLD", "B0", "B1", "E1", "E2", "E3", "E4"]
synth = [0.965, 0.935, 0.918, 0.941, 0.958, 0.964, 0.320]
real = [0.250, 0.236, 0.226, 0.265, 0.311, 0.355, 0.348]
fig, ax = plt.subplots(figsize=(8, 4))
grouped(ax, conds, synth, real, "Synthetic test (n=146)", "Real test (n=59)", BLUE, ORANGE,
        lambda v: f"{v:.2f}", 1.12)
ax.set_ylabel("Macro-F1")
ax.set_title("Synthetic accuracy does not transfer to real reviews (Linear SVM)",
             loc="left", fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_synth_vs_real.png", dpi=200)

# 2. vocabulary shift (results/final/diagnostics.json)
fig, ax = plt.subplots(figsize=(6, 3.2))
labels = ["Synthetic test", "Real test"]
vals = [4.3, 81.0]
bars = ax.barh(labels, vals, color=[BLUE, ORANGE], height=0.5, zorder=2)
for r, v in zip(bars, vals):
    ax.text(v + 1.5, r.get_y() + r.get_height() / 2, f"{v:.0f}%", va="center", fontsize=11)
ax.set_xlim(0, 100)
ax.invert_yaxis()
ax.set_xlabel("Words never seen in synthetic training data")
for s in ("top", "right", "bottom"):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_title("Out-of-vocabulary rate", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_oov.png", dpi=200)

# 3. feedback: per-class correct on the code-switching set, before/after
cls = ["ORDER", "DELIVERY", "PAYMENT", "REFUND", "ACCOUNT"]
before = [2, 2, 3, 3, 10]
after = [8, 5, 7, 8, 10]
fig, ax = plt.subplots(figsize=(8, 4))
grouped(ax, cls, before, after, "Before feedback", "After feedback (27 user examples)", GRAY, BLUE,
        lambda v: f"{v}", 13.5)
ax.set_yticks(range(0, 11, 2))
ax.set_ylabel("Correct out of 10")
ax.set_title("Kazakh–Russian code-switching set: 40% → 76% correct", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_feedback.png", dpi=200)
print("saved to", OUT)
