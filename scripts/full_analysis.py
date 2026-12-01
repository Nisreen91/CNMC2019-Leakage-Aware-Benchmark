"""LEAP full analysis from saved logits only (pre-specified protocol, leap/evaluate.py v3). No training.

Usage: LEAP_WS=outputs python3 scripts/full_analysis.py <out_dir> [n_boot]
(LEAP_WS = workspace with 03_Data, 06_Predictions, 08_Logs/registry; the repository folder outputs/ has this layout.)
Portability edit (Dec 2026): the LEAP library is imported from leap/src instead of being extracted from leap_code.zip; the code is identical.
Registry entries are loaded directly (integrity verified separately), so checkpoints need not be present.
"""
import os, sys, json, glob, time, hashlib, zipfile
import numpy as np, pandas as pd

WS = os.environ["LEAP_WS"]; OUT = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else None
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.environ.get("LEAP_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap", "src")))
sha = "924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95 (leap_code.zip v3; see leap/CODE_ARCHIVE_MANIFEST.json)"
from leap import config as C, evaluate as E
from sklearn.metrics import roc_auc_score
if NB: C.N_BOOT = NB
log = open(os.path.join(OUT, "analysis_log.txt"), "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
P("code sha256", sha, "| n_boot", C.N_BOOT, "|", time.strftime("%Y-%m-%d %H:%M:%S"))

man = pd.read_csv(os.path.join(WS, "03_Data", "manifest.csv"), dtype={"subject": str})
labels = man["label"].values.astype(int); subjects = man["subject"].values.astype(str)
reg = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(WS, "08_Logs", "registry", "*.json")))]
P("registry entries:", len(reg), pd.Series([e["spec"]["model"] for e in reg]).value_counts().to_dict())

# ---------------- per-run evaluation (all conditions) ----------------
rows, store = E.evaluate_all(labels, subjects, reg)
# add accuracy (exploratory) and patient-level sens/spec at the same threshold
for r in rows:
    k = (r["condition"], r["model"], r["arm"], r["seed"]); s = store[k]
    y = labels[s["idx"]]; p = s["p"]; t = s["t"]
    r["holdout_accuracy"] = float(((p >= t).astype(int) == y).mean())
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    f1n = 2 * r["holdout_macro_f1"] - r["holdout_f1_all"]
    r["holdout_weighted_f1"] = float((n1 * r["holdout_f1_all"] + n0 * f1n) / (n1 + n0))
    pp, py, _ = E.patient_level(p, y, subjects[s["idx"]])
    tm = E.threshold_metrics(py, pp, t)
    r.update(patient_sensitivity=float(tm["sensitivity"]), patient_specificity=float(tm["specificity"]),
             patient_n_fp=int(((pp >= t) & (py == 0)).sum()), patient_n_fn=int(((pp < t) & (py == 1)).sum()),
             patient_n_neg=int((py == 0).sum()), patient_n_pos=int((py == 1).sum()))
df = pd.DataFrame(rows)
df.drop(columns=["platt", "per_fold_auroc"]).to_csv(os.path.join(OUT, "per_run_metrics.csv"), index=False)
# Platt parameters per fold model
pl = [dict(condition=r["condition"], model=r["model"], arm=r["arm"], seed=r["seed"], **c) for r in rows for c in r["platt"]]
pd.DataFrame(pl).to_csv(os.path.join(OUT, "platt_parameters.csv"), index=False)
cols = [c for c in df.columns if c.startswith(("holdout_", "patient_", "internal_auroc", "oof_"))]
g = df.groupby(["condition", "model", "arm"])
summ = g[cols].agg(["mean", "std"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.join(g["seed"].nunique().rename("n_seeds")).reset_index()
summ.to_csv(os.path.join(OUT, "summary_mean_sd_over_seeds.csv"), index=False)
P("groups per condition:", df.groupby("condition").size().to_dict())

# ---------------- leakage quantities ----------------
L = pd.DataFrame(sum((E.leakage(rows, c) for c in ("main", "macenko", "hed_aug")), []))
L.to_csv(os.path.join(OUT, "leakage_per_seed.csv"), index=False)
Ls = L.drop(columns="seed").groupby(["condition", "model"]).agg(["mean", "std", "min", "max", "count"])
Ls.columns = [f"{a}_{b}" for a, b in Ls.columns]; Ls.reset_index().to_csv(os.path.join(OUT, "leakage_summary.csv"), index=False)

# ---------------- bootstrap: hold-out effect (R - S) ----------------
t0 = time.time()
HE = [E.holdout_effect_ci(store, labels, subjects, mdl, c)
      for (c, mdl) in sorted({(r["condition"], r["model"]) for r in rows if r["condition"] != "vitref"})
      if (c, mdl, "S", 42) in store and (c, mdl, "R", 42) in store]
pd.DataFrame(HE).to_csv(os.path.join(OUT, "holdout_effect_bootstrap.csv"), index=False)
P("holdout-effect bootstrap done", len(HE), round(time.time() - t0), "s")

# ---------------- pre-specified tests: each model vs EfficientNet-B0, arm S, Holm ----------------
present = sorted({r["model"] for r in rows if r["condition"] == "main"})
E.ALL_MODELS = [m for m in E.ALL_MODELS if m in present]
T = pd.DataFrame(E.prespecified_tests(store, labels, subjects, arm="S"))
T.to_csv(os.path.join(OUT, "prespecified_tests_armS_holm.csv"), index=False)
P("pre-specified tests:", len(T), "rows; models", E.ALL_MODELS, round(time.time() - t0), "s")

# ---------------- baselines ----------------
dev = np.where(man["split"].values == "dev")[0]; ho = np.where(man["split"].values == "holdout")[0]
B = E.baselines(labels, dev, ho); json.dump(B, open(os.path.join(OUT, "baselines.json"), "w"), indent=1)

# ---------------- subject composition (R3.4) ----------------
comp = []
for name, sub in [(f"fold_{k}", man[(man.split == "dev") & (man.fold == k)]) for k in range(3)] + [("holdout", man[man.split == "holdout"])]:
    per = sub.groupby("subject").agg(label=("label", "first"), n=("label", "size"))
    comp.append(dict(partition=name, cells=len(sub), cells_ALL=int(sub.label.sum()), cells_normal=int((sub.label == 0).sum()),
                     subjects=len(per), subjects_ALL=int(per.label.sum()), subjects_normal=int((per.label == 0).sum()),
                     cells_per_subject_median=float(per.n.median()), cells_per_subject_min=int(per.n.min()),
                     cells_per_subject_max=int(per.n.max()), cells_per_subject_IQR=f"{per.n.quantile(.25):.0f}-{per.n.quantile(.75):.0f}"))
pd.DataFrame(comp).to_csv(os.path.join(OUT, "subject_composition.csv"), index=False)

# ---------------- training summary from registry ----------------
tr = pd.DataFrame([dict(exp=e["spec"]["exp"], model=e["spec"]["model"], arm=e["spec"]["arm"], fold=e["spec"]["fold"], seed=e["spec"]["seed"],
                        hp_idx=e["spec"]["hp_idx"], stain=e["spec"]["stain"], best_epoch=e.get("best_epoch"), epochs_run=e.get("epochs_run"),
                        train_min=(e.get("train_sec") or e.get("total_sec", np.nan)) / 60, device=e.get("device"),
                        inner_val_auroc=e["inner_val_auroc"]) for e in reg])
tr.to_csv(os.path.join(OUT, "training_registry_summary.csv"), index=False)
sel = []
for m in sorted(tr.model.unique()):
    for arm in ("S", "R"):
        for k in range(3):
            h = __import__("leap.train", fromlist=["selected_hp"]).selected_hp(m, arm, k, reg)
            sel.append(dict(model=m, arm=arm, fold=k, selected_hp_idx=h))
pd.DataFrame(sel).to_csv(os.path.join(OUT, "selected_hyperparameters.csv"), index=False)
P("ALL DONE", time.strftime("%H:%M:%S"))
