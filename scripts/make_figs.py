"""Figures 3-5 and Supplementary Figures S1-S3 from saved outputs only.
Usage: python3 scripts/make_figs.py outputs results/analysis <out_dir>
Supplementary Figure S1 shows training loss, inner-validation log-loss, and inner-validation AUROC; the horizontal
jitter in Supplementary Figure S2 uses a deterministic hash. Supplementary Figure S3 reads
subject_probability_values_per_seed.csv, written to results/analysis by scripts/subject_level_analysis.py."""
import os, sys, json, glob, zlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
WS, A, OUT = sys.argv[1:4]
os.environ["LEAP_WS"] = WS
sys.path.insert(0, os.environ.get("LEAP_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap", "src")))
from leap import config as C, evaluate as E
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600})
OK = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
MODELS = ["LightGBM", "RBF-SVM", "EfficientNet-B0", "EfficientNet-B1", "ConvNeXt-Tiny", "ViT-Tiny", "Swin-Tiny"]
run = pd.read_csv(os.path.join(A, "per_run_metrics.csv")); main = run[run.condition == "main"]
models = [m for m in MODELS if m in set(main.model)]
os.makedirs(OUT, exist_ok=True)

# ---------- Figure 4: leakage (internal CV vs hold-out AUROC, arms S and R) ----------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, col, lab in [(axes[0], "internal_auroc", "Internal CV AUROC"), (axes[1], "holdout_auroc", "Hold-out AUROC")]:
    for j, m in enumerate(models):
        for arm, dx, c, mk in [("S", -0.15, OK[5], "o"), ("R", 0.15, OK[6], "s")]:
            v = main[(main.model == m) & (main.arm == arm)][col].values
            ax.scatter(np.full(len(v), j + dx) + np.linspace(-0.05, 0.05, len(v)), v, s=9, color=c, alpha=0.55, marker=mk, lw=0)
            ax.errorbar(j + dx, v.mean(), yerr=v.std(ddof=1), fmt=mk, color=c, ms=4.5, capsize=2, lw=1,
                        label=("Arm S (subject-disjoint)" if arm == "S" else "Arm R (random image-level)") if j == 0 else None)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=35, ha="right"); ax.set_ylabel(lab)
    ax.grid(axis="y", lw=0.3, color="#cccccc")
axes[0].text(-0.12, 1.02, "a", transform=axes[0].transAxes, weight="bold", fontsize=10)
axes[1].text(-0.08, 1.02, "b", transform=axes[1].transAxes, weight="bold", fontsize=10)
axes[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure4_leakage.png"), facecolor="white"); plt.close(fig)

# ---------- hold-out probabilities per (model, arm, seed) ----------
man = pd.read_csv(os.path.join(WS, "03_Data", "manifest.csv"), dtype={"subject": str})
labels, subjects = man.label.values.astype(int), man.subject.values.astype(str)
reg = [json.load(open(f)) for f in glob.glob(os.path.join(WS, "08_Logs", "registry", "*.json"))]
groups = {k: v for k, v in E.run_groups(reg).items() if k[0] == "main"}
store = {}
for (c, m, arm, s), folds in groups.items():
    a = E.assemble(folds, labels, subjects)
    store[(m, arm, s)] = a

# ---------- Figure 3: reliability diagrams on hold-out, arm S, pooled over seeds ----------
bins = np.linspace(0, 1, C.ECE_BINS + 1)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
for ax, m in zip(axes.flat, models):
    for key, c, lab in [("p_holdout_uncal", OK[1], "Uncalibrated"), ("p_holdout", OK[5], "Platt-calibrated")]:
        if m == "RBF-SVM" and key == "p_holdout_uncal":
            continue
        ps, ys = [], []
        for s in C.SEEDS:
            if (m, "S", s) in store:
                a = store[(m, "S", s)]; ps.append(a[key]); ys.append(labels[a["idx_holdout"]])
        p, y = np.concatenate(ps), np.concatenate(ys)
        b = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
        xs = [p[b == i].mean() for i in range(len(bins) - 1) if (b == i).sum() >= 10]
        yv = [y[b == i].mean() for i in range(len(bins) - 1) if (b == i).sum() >= 10]
        ax.plot(xs, yv, "-o", color=c, ms=2.5, lw=1, label=lab)
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.text(0.03, 0.92, m, transform=ax.transAxes, fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes.flat[-1].axis("off")
handles, labs = axes.flat[2].get_legend_handles_labels()
axes.flat[-1].legend(handles, labs, frameon=False, loc="center", fontsize=7)
fig.supxlabel("Mean predicted probability of ALL", fontsize=8); fig.supylabel("Observed proportion of ALL", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure3_reliability.png"), facecolor="white"); plt.close(fig)

# ---------- Figure 5: paired bootstrap differences vs EfficientNet-B0 (arm S) ----------
T = pd.read_csv(os.path.join(A, "prespecified_tests_armS_holm.csv"))
T["model"] = T["A"].str.split(" ").str[1]
names = {"auroc": "ΔAUROC", "balanced_accuracy": "ΔBalanced accuracy", "brier": "ΔBrier score (lower is better)"}
_rc4 = plt.rc_context({"xtick.labelsize": 7.5}); _rc4.__enter__()     # x-axis tick labels of Figure 5 only
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
order = [m for m in models if m != "EfficientNet-B0"]
for ax, met in zip(axes, ["auroc", "balanced_accuracy", "brier"]):
    sub = T[T.metric == met].set_index("model").loc[order]
    y = np.arange(len(order))[::-1]
    for yi, (m, r) in zip(y, sub.iterrows()):
        c = OK[5] if r["p_holm"] < 0.05 else "#555555"
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=c, lw=1.2); ax.plot(r["diff"], yi, "o", color=c, ms=4)
    ax.axvline(0, color="grey", lw=0.8, ls=":"); ax.set_xlabel(names[met], fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(order)
    # identical x-axis format in all panels: tick spacing 0.05, two decimals, typographic minus sign
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", "\u2212") if abs(v) > 1e-12 else "0.00"))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure5_bootstrap.png"), facecolor="white"); plt.close(fig)
_rc4.__exit__(None, None, None)

# ---------- SI: training and inner-validation curves by epoch (arm S main runs) ----------
deep = [m for m in models if m in C.DEEP_MODELS]
rows = [("train_loss", "Training loss\n(weighted BCE)"), ("val_logloss", "Inner-validation\nlog-loss"), ("val_auroc", "Inner-validation\nAUROC")]
fig, axes = plt.subplots(3, len(deep), figsize=(7.4, 5.0), sharex="col", sharey="row")
for j, m in enumerate(deep):
    for e in reg:
        s = e["spec"]
        if s["model"] == m and s["arm"] == "S" and s["exp"] in ("E1",) and s["stain"] == "none":
            cv = json.load(open(os.path.join(WS, "08_Logs", "curves", e["run_id"] + ".json")))
            for i, (k, _) in enumerate(rows):
                axes[i, j].plot([c["epoch"] for c in cv], [c[k] for c in cv], lw=0.6, color=OK[5], alpha=0.6)
    axes[0, j].set_title(m, fontsize=7)
    axes[-1, j].set_xlabel("Epoch", fontsize=7)
for i, (_, lab) in enumerate(rows):
    axes[i, 0].set_ylabel(lab, fontsize=7)
for ax in axes.ravel():
    ax.tick_params(labelsize=6.5); ax.grid(lw=0.3, color="#dddddd")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "FigureS1_curves.png"), facecolor="white"); plt.close(fig)

# ---------- SI: subject-level hold-out probabilities (arm S, seed-averaged) ----------
fig, ax = plt.subplots(figsize=(7.0, 2.8))
for j, m in enumerate(models):
    acc = {}
    for s in C.SEEDS:
        if (m, "S", s) not in store: continue
        a = store[(m, "S", s)]; ih = a["idx_holdout"]
        pp, py, us = E.patient_level(a["p_holdout"], labels[ih], subjects[ih])
        for u, p_, y_ in zip(us, pp, py): acc.setdefault(u, [y_, []])[1].append(p_)
    for u, (y_, pl) in acc.items():
        ax.scatter(j + (0.12 if y_ else -0.12) + np.random.default_rng(zlib.crc32(str(u).encode())).uniform(-0.06, 0.06), np.mean(pl),
                   s=10, color=OK[6] if y_ else OK[5], marker="s" if y_ else "o", lw=0)
ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=30, ha="right")
ax.set_ylabel("Subject mean probability of ALL"); ax.set_ylim(0, 1)
ax.scatter([], [], color=OK[5], marker="o", s=10, label="Normal subjects (n = 15)"); ax.scatter([], [], color=OK[6], marker="s", s=10, label="ALL subjects (n = 13)")
ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.tight_layout()
fig.savefig(os.path.join(OUT, "FigureS2_subject_probabilities.png"), facecolor="white"); plt.close(fig)

# ---------- SI: subject mean probability of ALL, development vs hold-out (arm S) ----------
with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False}):
    DEV, HO = "#7f7f7f", "#1f3a68"
    sv = pd.read_csv(os.path.join(A, "subject_probability_values_per_seed.csv"), dtype={"subject": str})
    sv = sv.groupby(["model", "cohort", "subject", "label"], as_index=False).value.mean()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (lab, ttl) in zip(axes, ((0, "(a) Normal subjects"), (1, "(b) ALL subjects"))):
        for i, m in enumerate(MODELS):
            for dx, co, col in ((-0.18, "development", DEV), (0.18, "holdout", HO)):
                v = sv[(sv.model == m) & (sv.cohort == co) & (sv.label == lab)].value.values
                ax.scatter(i + dx + rng.uniform(-0.07, 0.07, len(v)), v, s=5, facecolors="none", edgecolors=col, linewidths=0.5)
                ax.hlines(np.median(v), i + dx - 0.14, i + dx + 0.14, color=col, lw=1.2)
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=45, ha="right", fontsize=6.5)
        ax.set_ylim(0, 1); ax.set_title(ttl, loc="left", fontsize=7.5)
    axes[0].set_ylabel("Subject mean probability of ALL")
    axes[1].scatter([], [], s=8, facecolors="none", edgecolors=DEV, label="Development (unseen outer fold)")
    axes[1].scatter([], [], s=8, facecolors="none", edgecolors=HO, label="Hold-out")
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    fig.savefig(os.path.join(OUT, "FigureS3_prediction_distributions.png"), dpi=600, bbox_inches="tight"); plt.close(fig)
print("figures done")
