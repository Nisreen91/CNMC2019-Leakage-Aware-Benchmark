"""Figure 2: pooled confusion matrices on the hold-out set (arm S) at cell and subject level, all seven models.

Reads confusion_matrices_pooled.csv, written by scripts/confusion_matrices.py. No training or refitting.
Percentages are computed within each true class; counts are summed over the five seeds.

Usage: python3 scripts/make_figure2_confusion.py <analysis_dir> <out_dir>
"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
A, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
with open(os.path.join(A, "confusion_matrices_pooled.csv")) as f:
    rows = list(csv.DictReader(f))
cmap = LinearSegmentedColormap.from_list("white_blue", ["#FFFFFF", "#0072B2"])

fig, axes = plt.subplots(2, 7, figsize=(7.2, 2.75))
for j, r in enumerate(rows):
    for i, (prefix, level) in enumerate([("cell", "Cells"), ("subj", "Subjects")]):
        M = np.array([[int(r[prefix + "_TP"]), int(r[prefix + "_FN"])],
                      [int(r[prefix + "_FP"]), int(r[prefix + "_TN"])]])
        P = M / M.sum(1, keepdims=True)
        ax = axes[i, j]; ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{100 * P[a, b]:.1f}%\n({M[a, b]:,})", ha="center", va="center", fontsize=6.2,
                        color="white" if P[a, b] > 0.7 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.tick_params(length=0)
        ax.set_xticklabels(["ALL", "Normal"] if i == 1 else ["", ""], fontsize=6.5)
        ax.set_yticklabels(["ALL", "Normal"] if j == 0 else ["", ""], fontsize=6.5, rotation=90, va="center")
        for s in ax.spines.values(): s.set_linewidth(0.5)
        if i == 0: ax.set_title(r["model"], fontsize=7)
        if j == 0: ax.set_ylabel(f"{level}\nTrue class", fontsize=7)
        if i == 1 and j == 3: ax.set_xlabel("Predicted class", fontsize=7)
fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.13, wspace=0.08, hspace=0.08)
fig.text(0.004, 0.94, "a", weight="bold", fontsize=10); fig.text(0.004, 0.49, "b", weight="bold", fontsize=10)
fig.savefig(os.path.join(OUT, "Figure2_confusion.png"), dpi=600, facecolor="white"); plt.close(fig)
