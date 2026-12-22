"""Figure 2 and Supplementary Table S17: pooled confusion-matrix counts on the hold-out set, arm S, all seven models.

Saved LEAP outputs only. No training, refitting or tuning. For each model and seed, the hold-out
prediction, the Platt calibration, the development-selected Youden threshold and the subject-level aggregation
(mean cell probability per subject) are produced by the unchanged LEAP functions (leap/evaluate.py). A prediction
is ALL if p >= threshold, as in LEAP. Counts are summed over the five seeds (same 1,867 cells and 28 subjects
each time). Sensitivity and specificity from the pooled counts are checked against the published per-run metrics.

Usage: python3 scripts/confusion_matrices.py <repository_root> <out_dir>
"""
import os, sys, json, glob
import numpy as np, pandas as pd
ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
os.environ["LEAP_WS"] = os.path.join(ROOT, "outputs")
sys.path.insert(0, os.path.join(ROOT, "leap", "src"))
from leap import config as C, evaluate as E

MODELS = ["LightGBM", "RBF-SVM", "EfficientNet-B0", "EfficientNet-B1", "ConvNeXt-Tiny", "ViT-Tiny", "Swin-Tiny"]
man = pd.read_csv(os.path.join(C.WS, "03_Data", "manifest.csv"), dtype={"subject": str})
labels = man["label"].values.astype(int); subjects = man["subject"].values.astype(str)
reg = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(C.WS, "08_Logs", "registry", "*.json")))]
groups = E.run_groups(reg)
pub = pd.read_csv(os.path.join(ROOT, "results", "analysis", "per_run_metrics.csv"))
pub = pub[(pub["condition"] == "main") & (pub["arm"] == "S")].set_index(["model", "seed"])

def cm(y, yh):
    return dict(TP=int(((y == 1) & (yh == 1)).sum()), FN=int(((y == 1) & (yh == 0)).sum()),
                FP=int(((y == 0) & (yh == 1)).sum()), TN=int(((y == 0) & (yh == 0)).sum()))

per_seed, log = [], []
maxdev = 0.0
for m in MODELS:
    for s in C.SEEDS:
        a = E.assemble(groups[("main", m, "S", s)], labels, subjects)
        t = E.youden(a["oof_y"], a["oof_p"])
        ih = a["idx_holdout"]; y = labels[ih]; sj = subjects[ih]
        c = cm(y, (a["p_holdout"] >= t).astype(int))
        pp, py, _ = E.patient_level(a["p_holdout"], y, sj)
        sc = cm(np.asarray(py), (np.asarray(pp) >= t).astype(int))
        r = pub.loc[(m, s)]
        checks = {"threshold": (t, r["holdout_threshold"]),
                  "cell_sens": (c["TP"] / (c["TP"] + c["FN"]), r["holdout_sensitivity"]),
                  "cell_spec": (c["TN"] / (c["TN"] + c["FP"]), r["holdout_specificity"])}
        if "patient_sensitivity" in r.index:
            checks["subj_sens"] = (sc["TP"] / (sc["TP"] + sc["FN"]), r["patient_sensitivity"])
            checks["subj_spec"] = (sc["TN"] / (sc["TN"] + sc["FP"]), r["patient_specificity"])
        for k, (u, v) in checks.items(): maxdev = max(maxdev, abs(u - v))
        assert c["TP"] + c["FN"] + c["FP"] + c["TN"] == 1867 and sum(sc.values()) == 28
        per_seed.append(dict(model=m, seed=s, threshold=t, **{f"cell_{k}": v for k, v in c.items()},
                             **{f"subj_{k}": v for k, v in sc.items()}))
ps = pd.DataFrame(per_seed); ps.to_csv(os.path.join(OUT, "confusion_matrices_per_seed.csv"), index=False)
pooled = ps.groupby("model", sort=False)[[c for c in ps.columns if c.startswith(("cell_", "subj_"))]].sum().reset_index()
pooled["cell_sens"] = pooled.cell_TP / (pooled.cell_TP + pooled.cell_FN)
pooled["cell_spec"] = pooled.cell_TN / (pooled.cell_TN + pooled.cell_FP)
pooled["subj_sens"] = pooled.subj_TP / (pooled.subj_TP + pooled.subj_FN)
pooled["subj_spec"] = pooled.subj_TN / (pooled.subj_TN + pooled.subj_FP)
pooled.to_csv(os.path.join(OUT, "confusion_matrices_pooled.csv"), index=False)
msg = f"max |per-seed value - published| (threshold, cell and subject sensitivity/specificity): {maxdev:.2e}"
print(msg); print(pooled.to_string())
open(os.path.join(OUT, "confusion_matrices_log.txt"), "w").write(msg + "\n" + pooled.to_string() + "\n")
assert maxdev < 1e-9
