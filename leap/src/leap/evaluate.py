"""Post-hoc evaluation from saved logits only (no retraining).

Per (model, arm, seed, condition): Platt per fold model on its own outer held-out fold; hold-out
probability = mean of the three calibrated fold-model probabilities; Youden threshold on pooled
out-of-fold calibrated development predictions; patient level = mean cell probability per subject.
Statistics: paired, class-stratified, two-level (subject x seed) bootstrap; Holm adjustment.
"""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from . import config as C
from .train import registry

ALL_MODELS = C.CLASSICAL_MODELS + list(C.DEEP_MODELS)
from scipy.special import expit


def sig(z):
    """Numerically stable logistic function in float64 (no overflow; exact 0/1 limits only beyond |z| ~ 37)."""
    return expit(np.asarray(z, dtype=np.float64))


# ---------------- metrics ----------------
def ece(y, p, bins=C.ECE_BINS):
    e = np.linspace(0, 1, bins + 1); b = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def threshold_metrics(y, p, t):
    yh = (p >= t).astype(int)
    tp, tn = ((yh == 1) & (y == 1)).sum(), ((yh == 0) & (y == 0)).sum()
    fp, fn = ((yh == 1) & (y == 0)).sum(), ((yh == 0) & (y == 1)).sum()
    se, sp = tp / max(1, tp + fn), tn / max(1, tn + fp)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn); f1n = 2 * tn / max(1, 2 * tn + fn + fp)
    return dict(balanced_accuracy=(se + sp) / 2, sensitivity=se, specificity=sp, f1_all=f1, macro_f1=(f1 + f1n) / 2)


def all_metrics(y, p, t, p_uncal=None):
    m = dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=float(np.mean((p - y) ** 2)),
             ece=ece(y, p), threshold=float(t), **threshold_metrics(y, p, t))
    if p_uncal is not None:
        m.update(brier_uncal=float(np.mean((p_uncal - y) ** 2)), ece_uncal=ece(y, p_uncal))
    return {k: float(v) for k, v in m.items()}


def youden(y, p):
    f, t, th = roc_curve(y, p)
    return float(min(1.0, th[np.argmax(t - f)]))


# ---------------- assembling runs ----------------
def run_groups(reg=None):
    """Map (condition, model, arm, seed) -> {fold: registry entry}. condition: 'main', 'macenko', 'hed_aug', 'vitref'."""
    reg = reg or registry()
    from .train import selected_hp
    sel = {}
    groups = {}
    for e in reg:
        s = e["spec"]
        if s["exp"] in ("E0a", "E0b"):
            key = (s["model"], s["arm"], s["fold"])
            if key not in sel:
                sel[key] = selected_hp(s["model"], s["arm"], s["fold"], reg)
            if s["hp_idx"] != sel[key]:
                continue
            cond = "main"
        elif s["exp"] in ("E1", "E2"):
            cond = "main"
        elif s["exp"] == "E3":
            cond = s["stain"]
        else:
            cond = "vitref"
        groups.setdefault((cond, s["model"], s["arm"], s["seed"]), {})[s["fold"]] = e
    return {k: v for k, v in groups.items() if len(v) == C.N_FOLDS}


def assemble(folds, labels, subjects):
    """Returns dev OOF and hold-out arrays for one (condition, model, arm, seed)."""
    oof_z, oof_p, oof_y, per_fold_auc, cal, ho_cal, ho_unc = [], [], [], [], [], [], []
    for k in range(C.N_FOLDS):
        d = np.load(C.path("06_Predictions", folds[k]["run_id"] + ".npz"))
        zt, it = d["z_outer_test"].astype(np.float64), d["idx_outer_test"]
        yt = labels[it]
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(zt[:, None], yt)
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        cal.append(dict(fold=k, a=a, b=b))
        oof_p.append(sig(a * zt + b)); oof_y.append(yt); per_fold_auc.append(roc_auc_score(yt, zt))
        zh = d["z_holdout"].astype(np.float64)
        ho_cal.append(sig(a * zh + b)); ho_unc.append(sig(zh))
        ih = d["idx_holdout"]
    return dict(oof_p=np.concatenate(oof_p), oof_y=np.concatenate(oof_y), internal_auroc=float(np.mean(per_fold_auc)),
                per_fold_auroc=[float(x) for x in per_fold_auc], platt=cal, idx_holdout=ih,
                p_holdout=np.mean(ho_cal, axis=0), p_holdout_uncal=np.mean(ho_unc, axis=0))


def patient_level(p, y, subj):
    us = np.unique(subj)
    return np.array([p[subj == s].mean() for s in us]), np.array([y[subj == s][0] for s in us]), us


def evaluate_all(labels, subjects, reg=None):
    """labels, subjects: arrays indexed by manifest idx. Returns (rows, cache of hold-out probabilities)."""
    rows, store = [], {}
    for (cond, model, arm, seed), folds in sorted(run_groups(reg).items(), key=lambda kv: str(kv[0])):
        a = assemble(folds, labels, subjects)
        t = youden(a["oof_y"], a["oof_p"])
        ih = a["idx_holdout"]; y = labels[ih]; sj = subjects[ih]
        cell = all_metrics(y, a["p_holdout"], t, None if model == "RBF-SVM" else a["p_holdout_uncal"])
        pp, py, _ = patient_level(a["p_holdout"], y, sj)
        pat = dict(patient_auroc=float(roc_auc_score(py, pp)),
                   patient_balanced_accuracy=float(threshold_metrics(py, pp, t)["balanced_accuracy"]))
        dev = all_metrics(a["oof_y"], a["oof_p"], t)
        rows.append(dict(condition=cond, model=model, arm=arm, seed=seed, internal_auroc=a["internal_auroc"],
                         per_fold_auroc=a["per_fold_auroc"], oof_pooled_auroc_cal=dev["auroc"],
                         **{f"holdout_{k}": v for k, v in cell.items()}, **pat, platt=a["platt"]))
        store[(cond, model, arm, seed)] = dict(p=a["p_holdout"], t=t, idx=ih)
    return rows, store


def baselines(labels, split_dev, idx_holdout):
    y = labels[idx_holdout]; prev = labels[split_dev].mean()
    return dict(majority_ALL=dict(auroc=0.5, balanced_accuracy=0.5, sensitivity=1.0, specificity=0.0,
                                  brier=float(np.mean((1 - y) ** 2))),
                prevalence=dict(p=float(prev), auroc=0.5, brier=float(np.mean((prev - y) ** 2)), ece=float(abs(prev - y.mean()))))


def leakage(rows, cond="main"):
    """Per model and seed: inflation, optimism gap (per arm), hold-out effect."""
    r = {(x["model"], x["arm"], x["seed"]): x for x in rows if x["condition"] == cond}
    out = []
    for (m, arm, s) in r:
        if arm != "S" or (m, "R", s) not in r:
            continue
        S, R = r[(m, "S", s)], r[(m, "R", s)]
        out.append(dict(condition=cond, model=m, seed=s, inflation=R["internal_auroc"] - S["internal_auroc"],
                        optimism_S=S["internal_auroc"] - S["holdout_auroc"], optimism_R=R["internal_auroc"] - R["holdout_auroc"],
                        holdout_effect=R["holdout_auroc"] - S["holdout_auroc"]))
    return out


# ---------------- bootstrap ----------------
def _auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _metric(name, y, p, t):
    if name == "auroc":
        return _auc(y, p)
    if name == "brier":
        return np.mean((p - y) ** 2)
    yh = p >= t
    return 0.5 * ((yh & (y == 1)).sum() / (y == 1).sum() + (~yh & (y == 0)).sum() / (y == 0).sum())


def bootstrap(store, labels, subjects, a_key, b_key, metrics=("auroc", "balanced_accuracy", "brier"),
              n_boot=C.N_BOOT, seed=0):
    """Paired two-level bootstrap of the difference A - B (each metric averaged over seeds).
    a_key, b_key: (condition, model, arm). Level 1: subjects resampled within class; level 2: seeds resampled.
    The same subject and seed draws are used for A and B. Thresholds stay fixed."""
    seeds = sorted(s for (c, m, a, s) in store if (c, m, a) == a_key and (b_key + (s,)) in store)
    if not seeds:
        raise KeyError(f"No complete seed pairs for {a_key} vs {b_key}")
    ih = store[a_key + (seeds[0],)]["idx"]; y = labels[ih]; sj = subjects[ih]
    us = np.unique(sj); cls = np.array([y[sj == s][0] for s in us])
    cells = {s: np.where(sj == s)[0] for s in us}
    rng = np.random.default_rng(seed)
    PA = {s: store[a_key + (s,)] for s in seeds}; PB = {s: store[b_key + (s,)] for s in seeds}
    obs = {m: (np.mean([_metric(m, y, PA[s]["p"], PA[s]["t"]) for s in seeds]),
               np.mean([_metric(m, y, PB[s]["p"], PB[s]["t"]) for s in seeds])) for m in metrics}
    D = {m: np.empty(n_boot) for m in metrics}
    for b in range(n_boot):
        subs = np.concatenate([rng.choice(us[cls == c], size=(cls == c).sum(), replace=True) for c in (0, 1)])
        ix = np.concatenate([cells[s] for s in subs]); yb = y[ix]
        sd = rng.choice(seeds, size=len(seeds), replace=True)
        for m in metrics:
            D[m][b] = np.mean([_metric(m, yb, PA[s]["p"][ix], PA[s]["t"]) - _metric(m, yb, PB[s]["p"][ix], PB[s]["t"]) for s in sd])
    out = []
    for m in metrics:
        d = D[m]; p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        out.append(dict(A=" ".join(map(str, a_key)), B=" ".join(map(str, b_key)), metric=m, A_value=float(obs[m][0]),
                        B_value=float(obs[m][1]), diff=float(obs[m][0] - obs[m][1]),
                        ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5)), p_boot=float(p),
                        n_seeds=len(seeds), n_subjects=len(us), n_boot=n_boot))
    return out


def holm(rows, key="p_boot"):
    order = np.argsort([r[key] for r in rows]); n = len(rows); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (n - rank) * rows[i][key])); rows[i]["p_holm"] = float(run)
    return rows


def prespecified_tests(store, labels, subjects, arm="S", ref="EfficientNet-B0"):
    """Each model vs EfficientNet-B0 on hold-out AUROC, balanced accuracy, Brier (main condition), Holm-adjusted."""
    res = []
    for m in ALL_MODELS:
        if m != ref:
            res += bootstrap(store, labels, subjects, ("main", m, arm), ("main", ref, arm))
    return holm(res)


def holdout_effect_ci(store, labels, subjects, model, cond="main"):
    """Bootstrap CI of hold-out AUROC (arm R models) - hold-out AUROC (arm S models)."""
    return bootstrap(store, labels, subjects, (cond, model, "R"), (cond, model, "S"), metrics=("auroc",))[0]
