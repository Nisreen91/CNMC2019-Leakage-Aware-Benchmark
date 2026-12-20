"""Subject-weighted cell-level metrics and comparison of predicted probabilities between development and hold-out
subjects (Supplementary Tables S15 and S16; data for Supplementary Figure S3).

Uses saved LEAP outputs only: per-cell logits (outputs/06_Predictions), manifest, splits, and run registry. No model is
trained or refitted. Calibration (per-fold Platt map fitted on the fold's own outer test fold), the development-selected
Youden threshold, and the hold-out aggregation (mean of the three calibrated fold models) are reproduced with the
unchanged LEAP functions (leap/src/leap/evaluate.py) and checked against results/analysis/per_run_metrics.csv.

Usage: python3 scripts/subject_level_analysis.py <repository_root> <out_dir> [n_boot]
"""
import os, sys, json, glob, time
import numpy as np, pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
os.makedirs(OUT, exist_ok=True)
os.environ["LEAP_WS"] = os.path.join(ROOT, "outputs")
sys.path.insert(0, os.path.join(ROOT, "leap", "src"))
from leap import config as C, evaluate as E
from sklearn.linear_model import LogisticRegression

MODELS = ["LightGBM", "RBF-SVM", "EfficientNet-B0", "EfficientNet-B1", "ConvNeXt-Tiny", "ViT-Tiny", "Swin-Tiny"]
man = pd.read_csv(os.path.join(C.WS, "03_Data", "manifest.csv"), dtype={"subject": str})
labels = man["label"].values.astype(int); subjects = man["subject"].values.astype(str)
reg = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(C.WS, "08_Logs", "registry", "*.json")))]
groups = E.run_groups(reg)
log = open(os.path.join(OUT, "subject_level_analysis_log.txt"), "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
P("Subject-level analysis |", time.strftime("%Y-%m-%d %H:%M:%S"), "| n_boot", NB)

# ---------------------------------------------------------------- weighted AUROC (weighted Mann-Whitney, ties = 1/2)
def wauc(y, s, w=None):
    y = np.asarray(y); s = np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, start = np.unique(s, return_index=True); end = np.r_[start[1:], len(s)]
    wn = np.where(y == 0, w, 0.0); wp = np.where(y == 1, w, 0.0)
    cn = np.add.reduceat(wn, start); cp = np.add.reduceat(wp, start)
    below = np.cumsum(cn) - cn                       # negative weight strictly below each tie group
    num = np.sum(cp * (below + 0.5 * cn))
    return num / (wp.sum() * wn.sum())

def subj_weights(subj):
    u, inv, cnt = np.unique(subj, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]

def sw_threshold(y, p, t, subj):
    """Subject-weighted sensitivity / specificity: mean over subjects of the per-subject fraction of correct cells."""
    yh = (p >= t).astype(int); out = {}
    for c, name in ((1, "sensitivity"), (0, "specificity")):
        m = y == c; us = np.unique(subj[m])
        out[name] = float(np.mean([(yh[m][subj[m] == u] == c).mean() for u in us]))
    out["balanced_accuracy"] = 0.5 * (out["sensitivity"] + out["specificity"])
    return out

# ---------------------------------------------------------------- reconstruct every (model, arm, seed) from saved logits
def load(model, arm, seed):
    folds = groups[("main", model, arm, seed)]
    a = E.assemble(folds, labels, subjects)                    # unchanged LEAP aggregation (for cross-check)
    t = E.youden(a["oof_y"], a["oof_p"])                       # development-selected threshold (unchanged)
    per_fold = []
    for k in range(C.N_FOLDS):
        d = np.load(C.path("06_Predictions", folds[k]["run_id"] + ".npz"))
        zt, it = d["z_outer_test"].astype(np.float64), d["idx_outer_test"]
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(zt[:, None], labels[it])
        a_, b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        per_fold.append(dict(idx_test=it, z_test=zt, p_test=E.sig(a_ * zt + b_),
                             idx_ho=d["idx_holdout"], p_ho=E.sig(a_ * d["z_holdout"].astype(np.float64) + b_)))
    return dict(a=a, t=t, folds=per_fold)

R = {}
for m in MODELS:
    for arm in "SR":
        for s in C.SEEDS:
            R[(m, arm, s)] = load(m, arm, s)
ih = R[("Swin-Tiny", "S", 42)]["a"]["idx_holdout"]
for v in R.values(): assert np.array_equal(v["a"]["idx_holdout"], ih)
yH, sH = labels[ih], subjects[ih]; wH = subj_weights(sH)

# ---------------------------------------------------------------- cross-check against the per-run metrics of the main analysis
pub = pd.read_csv(os.path.join(ROOT, "results", "analysis", "per_run_metrics.csv"), dtype={"seed": int})
pub = pub[pub["condition"] == "main"].set_index(["model", "arm", "seed"])
mx = 0.0
for (m, arm, s), v in R.items():
    r = pub.loc[(m, arm, s)]
    mx = max(mx, abs(v["t"] - r["holdout_threshold"]), abs(wauc(yH, v["a"]["p_holdout"]) - r["holdout_auroc"]), abs(v["a"]["internal_auroc"] - r["internal_auroc"]),
             abs(np.mean([wauc(labels[f["idx_test"]], f["z_test"]) for f in v["folds"]]) - r["internal_auroc"]))
P("max |reconstructed - main analysis| over threshold, hold-out AUROC and internal CV AUROC:", f"{mx:.2e}")
assert mx < 1e-9

# ---------------------------------------------------------------- Supplementary Table S15, per seed
rows = []
for (m, arm, s), v in R.items():
    pH = v["a"]["p_holdout"]; t = v["t"]
    cv_conv, cv_sw = [], []
    for f in v["folds"]:
        yt, st = labels[f["idx_test"]], subjects[f["idx_test"]]
        cv_conv.append(wauc(yt, f["z_test"])); cv_sw.append(wauc(yt, f["z_test"], subj_weights(st)))   # equal weight within fold
    thr = sw_threshold(yH, pH, t, sH)
    rows.append(dict(model=m, arm=arm, seed=s,
                     cv_auroc_conv=float(np.mean(cv_conv)), cv_auroc_sw_foldavg=float(np.mean(cv_sw)),
                     ho_auroc_conv=float(wauc(yH, pH)), ho_auroc_sw=float(wauc(yH, pH, wH)),
                     ho_sens_sw=thr["sensitivity"], ho_spec_sw=thr["specificity"], ho_balacc_sw=thr["balanced_accuracy"]))
per_seed = pd.DataFrame(rows)
per_seed["gap_conv"] = per_seed["cv_auroc_conv"] - per_seed["ho_auroc_conv"]
per_seed["gap_sw"] = per_seed["cv_auroc_sw_foldavg"] - per_seed["ho_auroc_sw"]
per_seed["ho_sw_minus_conv"] = per_seed["ho_auroc_sw"] - per_seed["ho_auroc_conv"]
per_seed.to_csv(os.path.join(OUT, "subject_weighted_metrics_per_seed.csv"), index=False)

# ---------------------------------------------------------------- paired two-level bootstrap (subjects within class, then seeds)
us = np.unique(sH); cls = np.array([yH[sH == u][0] for u in us]); cells = {u: np.where(sH == u)[0] for u in us}
rng = np.random.default_rng(int(os.environ.get("BOOT_SEED", 0)))
draws = []
for b in range(NB):
    subs = np.concatenate([rng.choice(us[cls == c], size=(cls == c).sum(), replace=True) for c in (0, 1)])
    sd = rng.choice(C.SEEDS, size=len(C.SEEDS), replace=True)
    draws.append((subs, sd))
def boot_sw(m, arm):
    PH = {s: R[(m, arm, s)]["a"]["p_holdout"] for s in C.SEEDS}
    sw = np.empty(NB)
    for b, (subs, sd) in enumerate(draws):
        ix = np.concatenate([cells[u] for u in subs])
        # weights per drawn copy: every occurrence of a subject keeps total weight 1 (multiplicity preserved)
        w = np.concatenate([np.full(len(cells[u]), 1.0 / len(cells[u])) for u in subs]); yb = yH[ix]
        sw[b] = np.mean([wauc(yb, PH[s][ix], w) for s in sd])
    return sw
summ = []
for m in MODELS:
    for arm in "SR":
        g = per_seed[(per_seed.model == m) & (per_seed.arm == arm)]
        bsw = boot_sw(m, arm)
        row = dict(model=m, arm=arm, n_seeds=len(g))
        for c in ["cv_auroc_conv", "cv_auroc_sw_foldavg", "ho_auroc_conv", "ho_auroc_sw", "ho_sw_minus_conv",
                  "gap_conv", "gap_sw", "ho_sens_sw", "ho_spec_sw", "ho_balacc_sw"]:
            row[c + "_mean"] = g[c].mean(); row[c + "_sd"] = g[c].std(ddof=1)
        row.update(ho_auroc_sw_ci_low=np.percentile(bsw, 2.5), ho_auroc_sw_ci_high=np.percentile(bsw, 97.5))
        summ.append(row)
S15 = pd.DataFrame(summ); S15.to_csv(os.path.join(OUT, "subject_weighted_metrics_summary.csv"), index=False)
P(S15[["model", "arm", "cv_auroc_conv_mean", "cv_auroc_sw_foldavg_mean", "ho_auroc_conv_mean", "ho_auroc_sw_mean",
       "gap_conv_mean", "gap_sw_mean"]].round(3).to_string())

# ---------------------------------------------------------------- Supplementary Table S16: predicted probabilities, development vs hold-out (arm S)
# Development subject value: mean calibrated probability of its cells from the fold model that held it out.
# Hold-out subject value: mean over the three fold models of the subject's mean calibrated probability.
# Both are averaged over seeds; seeds are resampled in the bootstrap, subjects are resampled within class and cohort.
def subj_vals(m, s):
    v = R[(m, "S", s)]; dev = {}
    for f in v["folds"]:
        st = subjects[f["idx_test"]]
        for u in np.unique(st): dev[u] = f["p_test"][st == u].mean()
    ho = {u: np.mean([f["p_ho"][sH == u].mean() for f in v["folds"]]) for u in us}
    return dev, ho
dev_subj = np.array(sorted({u for f in R[("Swin-Tiny", "S", 42)]["folds"] for u in np.unique(subjects[f["idx_test"]])}))
lab_of = {u: labels[subjects == u][0] for u in np.concatenate([dev_subj, us])}
rng2 = np.random.default_rng(int(os.environ.get("BOOT_SEED", 0)) + 1)
dev_cls = np.array([lab_of[u] for u in dev_subj])
d16, s16v = [], []
for m in MODELS:
    V = {s: subj_vals(m, s) for s in C.SEEDS}
    for s in C.SEEDS:
        for u in dev_subj: s16v.append(dict(model=m, seed=s, cohort="development", subject=u, label=lab_of[u], value=V[s][0][u]))
        for u in us: s16v.append(dict(model=m, seed=s, cohort="holdout", subject=u, label=lab_of[u], value=V[s][1][u]))
    for c, cname in ((0, "normal"), (1, "ALL")):
        du, hu = dev_subj[dev_cls == c], us[cls == c]
        D = np.array([[V[s][0][u] for u in du] for s in C.SEEDS]); H = np.array([[V[s][1][u] for u in hu] for s in C.SEEDS])
        Dm, Hm = D.mean(0), H.mean(0)
        bt = np.empty(NB)
        for b in range(NB):
            sd = rng2.integers(0, len(C.SEEDS), len(C.SEEDS))
            di = rng2.integers(0, len(du), len(du)); hi = rng2.integers(0, len(hu), len(hu))
            bt[b] = np.median(H[sd].mean(0)[hi]) - np.median(D[sd].mean(0)[di])
        d16.append(dict(model=m, cls=cname, n_dev_subjects=len(du), n_holdout_subjects=len(hu),
                        dev_median=np.median(Dm), holdout_median=np.median(Hm), diff_median=np.median(Hm) - np.median(Dm),
                        diff_ci_low=np.percentile(bt, 2.5), diff_ci_high=np.percentile(bt, 97.5)))
S16 = pd.DataFrame(d16); S16.to_csv(os.path.join(OUT, "subject_probability_comparison_summary.csv"), index=False)
pd.DataFrame(s16v).to_csv(os.path.join(OUT, "subject_probability_values_per_seed.csv"), index=False)
P(S16.round(3).to_string())
P("done", time.strftime("%H:%M:%S"))
