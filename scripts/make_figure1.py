"""Figure 1 (LEAP workflow). Usage: python3 scripts/make_figure1.py <out.png>. Portability edit (Dec 2026): output path argument."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2})
fig, ax = plt.subplots(figsize=(7.0, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, title, body, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", lw=0.8, ec="black", fc=fc))
    ax.text(x + 1.2, y + h - 1.6, title, weight="bold", va="top", ha="left", fontsize=6.8)
    ax.text(x + 1.2, y + h - 5.0, body, va="top", ha="left", fontsize=5.9, linespacing=1.38)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=8))
G = "#F2F2F2"
box(1, 39, 30, 22, "1  Data (C-NMC 2019)", "Development: 3 official folds\n10,661 cells, 73 subjects\nHold-out: preliminary-phase set\n1,867 cells, 28 subjects\nNo subject overlap (checked)", G)
box(35, 39, 30, 22, "2  Two evaluation arms", "Arm S: subject-disjoint folds\n(official, leave-one-fold-out)\nArm R: random image-level folds\n(stratified, 3 folds)\nInner 80/20 split for tuning", G)
box(69, 39, 30, 22, "3  Models (7) and training", "Frozen features: LightGBM, RBF-SVM\nCNN: EfficientNet-B0 and B1,\nConvNeXt-Tiny\nTransformer: ViT-Tiny, Swin-Tiny\n4 settings each (nested selection)\n5 seeds; early stopping on\ninner-validation AUROC", G)
box(1, 11, 30, 22, "4  Post-hoc (no retraining)", "Platt scaling per fold model\n(fitted on its outer fold)\nYouden threshold on pooled\nout-of-fold predictions\nHold-out: mean of 3 fold models\nSubject: mean cell probability")
box(35, 11, 30, 22, "5  Leakage quantities", "Inflation: CV AUROC (R) minus\nCV AUROC (S)\nOptimism gap: CV AUROC minus\nhold-out AUROC (each arm)\nHold-out effect: hold-out AUROC\n(R) minus hold-out AUROC (S)")
box(69, 11, 30, 22, "6  Evaluation and statistics", "Discrimination, threshold metrics\nBrier, ECE (before/after Platt)\nCell and subject level\nPaired two-level bootstrap\n(subjects x seeds), Holm\nStain ablation, ViT reference")
arrow(31, 50, 35, 50); arrow(65, 50, 69, 50); arrow(31, 22, 35, 22); arrow(65, 22, 69, 22)
ax.plot([84, 84, 16, 16], [39, 36.5, 36.5, 33.6], color="black", lw=0.8); arrow(16, 34.5, 16, 33.1)
ax.text(50, 4.0, "The hold-out set is never used for training, tuning, early stopping, calibration or threshold selection.", ha="center", fontsize=6.8, style="italic")
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "Figure1.png", dpi=600, bbox_inches="tight", facecolor="white")
