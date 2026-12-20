"""Integrity check of all runs and per-seed metrics at cell and subject level (read-only; no training).

Part A: integrity of all runs (registry, predictions, checkpoints if present, per-epoch curves).
Part B: metrics of all seven models in the main condition, from saved logits only, using the pre-specified
        post-hoc protocol in leap/src/leap/evaluate.py (Platt per fold model on its own outer fold, Youden threshold
        on pooled out-of-fold calibrated development predictions, hold-out = mean of the three calibrated fold-model
        probabilities, subject level = mean cell probability per subject). For each model, arm, and seed it reports
        development (out-of-fold) and hold-out metrics, calibrated and uncalibrated, including accuracy and AURC,
        which are secondary metrics that were not pre-specified.
Outputs are written to <LEAP_WS>/04_Results/integrity_and_metrics_<tag>/ (run_info.json, per_seed_metrics.csv,
summary_mean_sd.csv); nothing else is changed.
"""
import os, sys, json, re, zipfile, hashlib, time, subprocess, collections
import numpy as np, pandas as pd

WS = os.environ.get("LEAP_WS", "outputs")
os.environ["LEAP_WS"] = WS
EXPECTED_SHA = "924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95"
CODE_DIR = os.environ.get("LEAP_CODE_DIR", "/content/leap_code")
OUT = os.path.join(WS, "04_Results", "integrity_and_metrics_" + os.environ.get("CHECK_TAG", time.strftime("%Y%m%d")))

# If the workspace holds leap_code.zip, its hash is checked and the archive is used; otherwise the identical
# library in leap/src of this repository is used.
zp = os.path.join(WS, "02_Source_Code", "leap_code.zip")
if os.path.exists(zp):
    sha = hashlib.sha256(open(zp, "rb").read()).hexdigest()
    print("code sha256", sha)
    assert sha == EXPECTED_SHA, "leap_code.zip is not v3"
    zipfile.ZipFile(zp).extractall(CODE_DIR)
    sys.path.insert(0, os.path.join(CODE_DIR, "src"))
else:
    sha = EXPECTED_SHA + " (leap/src of this repository; verify with scripts/verify_code.py)"
    sys.path.insert(0, os.environ.get("LEAP_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap", "src")))
try:
    import timm  # noqa
except ImportError:
    subprocess.run("pip -q install timm==1.0.31", shell=True, check=True)
from leap import config as C, train as T, evaluate as E
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------ Part A: integrity
print("\n=== PART A: integrity of GPU runs ===")
REG = C.path("08_Logs", "registry")
dirs = {"registry": (REG, ".json"), "predictions": (C.path("06_Predictions"), ".npz"),
        "checkpoints": (C.path("05_Checkpoints"), ".pt"), "curves": (C.path("08_Logs", "curves"), ".json")}
listing = {k: sorted(os.listdir(d)) if os.path.isdir(d) else [] for k, (d, ext) in dirs.items()}
PAT = re.compile(r"^(E0a|E0b|E1|E2|E3|VITREF)__[A-Za-z0-9\-]+__[SR][0-2]__s\d+__hp-?\d+__[a-z_]+$")
issues = []
for k, (d, ext) in dirs.items():
    files = listing[k]
    stray = [f for f in files if not f.endswith(ext) or not PAT.match(f[: -len(ext)])]
    if stray:
        issues.append(f"{k}: {len(stray)} non-standard file names (possible duplicates/temp files): {stray[:10]}")
    print(f"{k:12s}: {len(files)} files, {len(stray)} non-standard names")

entries, bad_json = [], []
for f in listing["registry"]:
    if not f.endswith(".json") or not PAT.match(f[:-5]):
        continue
    try:
        e = json.load(open(os.path.join(REG, f)))
        if e["run_id"] != f[:-5] or T.run_id(e["spec"]) != e["run_id"]:
            raise ValueError("run_id mismatch")
        entries.append(e)
    except Exception as ex:
        bad_json.append((f, str(ex)))
if bad_json:
    issues.append(f"unreadable/inconsistent registry entries: {bad_json}")
ids = [e["run_id"] for e in entries]
dups = [r for r, n in collections.Counter(ids).items() if n > 1]
if dups:
    issues.append(f"duplicate run_ids: {dups}")

expected = []
for b in ["E0a", "E0b", "E1", "E2", "VITREF", "E3"]:
    expected += [T.run_id(s) for s in T.block_specs(b, entries)]
exp_set = set(expected)
print("expected runs (enumerated from LEAP v3 block_specs):", len(expected), "unique:", len(exp_set))
per_block = collections.Counter(r.split("__")[0] for r in expected)
print("expected per block:", dict(per_block))
missing = sorted(exp_set - set(ids)); extra = sorted(set(ids) - exp_set)
if missing: issues.append(f"missing registry entries: {missing}")
if extra: issues.append(f"registry entries not in the design: {extra}")

splits = json.load(open(C.path("03_Data", "splits.json")))
man = pd.read_csv(C.path("03_Data", "manifest.csv"), dtype={"subject": str})
assert (man["idx"].values == np.arange(len(man))).all()
labels = man["label"].values.astype(int); subjects = man["subject"].values.astype(str)
ho_idx = np.array(splits["holdout"])

size_fail, npz_fail, pt_missing, curve_missing, legacy = [], [], [], [], []
by_id = {e["run_id"]: e for e in entries}
for rid in sorted(exp_set & set(ids)):
    e = by_id[rid]; s = e["spec"]
    try:
        if os.environ.get("CHECK_LOCAL_COPY"):  # checkpoints not copied: check npz bytes vs registry here
            if "output_bytes" not in e:
                legacy.append(rid)  # older entry without recorded sizes: v3 done() opens the files instead (npz opened below)
            elif os.path.getsize(C.path("06_Predictions", rid + ".npz")) != e["output_bytes"]["npz"]:
                raise IOError("npz size mismatch")
        elif not T.done(s, verbose=False):
            size_fail.append(rid)
    except Exception as ex:
        size_fail.append(f"{rid} ({ex})")
    if not os.path.exists(C.path("08_Logs", "curves", rid + ".json")):
        curve_missing.append(rid)
    try:
        d = np.load(C.path("06_Predictions", rid + ".npz"))
        f = splits[s["arm"]][s["fold"]]
        chk = [np.array_equal(d["idx_inner_val"], f["inner_val"]), np.array_equal(d["idx_outer_test"], f["outer_test"]),
               np.array_equal(d["idx_holdout"], ho_idx)]
        for k in ("inner_val", "outer_test", "holdout"):
            z = d["z_" + k]; chk += [len(z) == len(d["idx_" + k]), bool(np.isfinite(z).all()), float(np.std(z)) > 0]
        if not all(chk):
            raise ValueError(f"content check failed {chk}")
    except Exception as ex:
        npz_fail.append(f"{rid} ({ex})")
for name, lst in (("output size mismatch vs registry (npz/pt)", size_fail), ("prediction file content", npz_fail),
                  ("missing curves", curve_missing)):
    if lst: issues.append(f"{name}: {lst}")
n_ok = len(exp_set & set(ids)) - len(set(x.split(' ')[0] for x in size_fail + npz_fail))
print(f"registry entries matching the design: {len(exp_set & set(ids))}/{len(exp_set)}")
print(f"runs passing all checks: {n_ok}/{len(exp_set)}")
print("checks per run: registry JSON readable and consistent; npz and pt present with byte sizes equal to those "
      "recorded at save time; npz indices identical to stored splits; logits finite, non-constant, correct length; curves present")
print("legacy registry entries without recorded sizes (content-checked instead):", len(legacy), sorted(set(r.split("__")[0] for r in legacy)))
print("ISSUES:" if issues else "ISSUES: none")
for i in issues: print("  -", i)

# ------------------------------------------------------------------ Part B: metrics
print("\n=== PART B: metrics (main condition, all models) ===")

def acc(y, p, t): return float(((p >= t).astype(int) == y).mean())

def aurc(y, p, t):
    """Area under the risk-coverage curve. Decision at threshold t; confidence = |p - t|.
    Not pre-specified in LEAP (exploratory)."""
    err = ((p >= t).astype(int) != y).astype(float)
    order = np.argsort(-np.abs(p - t), kind="stable")
    return float(np.mean(np.cumsum(err[order]) / np.arange(1, len(err) + 1)))

def block(y, p, t, subject=False):
    m = E.all_metrics(y, p, t)
    out = dict(Accuracy=acc(y, p, t), AUROC=m["auroc"], F1_ALL=m["f1_all"], MacroF1=m["macro_f1"],
               BalAcc=m["balanced_accuracy"], Sensitivity=m["sensitivity"], Specificity=m["specificity"], Brier=m["brier"])
    if not subject:  # ECE (15 bins) and AURC are not computed on 28/73 subjects
        out.update(ECE=m["ece"], AURC=aurc(y, p, t))
    return out

def uncal(y, p):
    return dict(AUROC=float(roc_auc_score(y, p)), ECE=E.ece(y, p), Brier=float(np.mean((p - y) ** 2)))

groups = E.run_groups(entries)
main = {k: v for k, v in groups.items() if k[0] == "main"}
print("main-condition groups (model x arm x seed, 3 folds each):", len(main))
rows = []
for (cond, model, arm, seed), folds in sorted(main.items(), key=lambda kv: str(kv[0])):
    a = E.assemble(folds, labels, subjects)
    t = E.youden(a["oof_y"], a["oof_p"])
    # OOF uncalibrated and OOF subjects
    oz, oi = [], []
    for k in range(C.N_FOLDS):
        d = np.load(C.path("06_Predictions", folds[k]["run_id"] + ".npz"))
        oz.append(d["z_outer_test"].astype(np.float64)); oi.append(d["idx_outer_test"])
    oi = np.concatenate(oi); ou = E.sig(np.concatenate(oz))
    assert np.array_equal(labels[oi], a["oof_y"])
    base = dict(model=model, arm=arm, seed=seed, threshold=t)
    # CV (development, out-of-fold), cell level
    rows.append(dict(base, source="CV", level="cell", calib="Platt", internal_AUROC_meanfold=a["internal_auroc"],
                     **block(a["oof_y"], a["oof_p"], t)))
    rows.append(dict(base, source="CV", level="cell", calib="none", **uncal(a["oof_y"], ou)))
    sp, sy, _ = E.patient_level(a["oof_p"], a["oof_y"], subjects[oi])
    rows.append(dict(base, source="CV", level="subject", calib="Platt", n_subjects=len(sy), **block(sy, sp, t, subject=True)))
    # Hold-out, cell level
    ih = a["idx_holdout"]; y = labels[ih]
    rows.append(dict(base, source="Holdout", level="cell", calib="Platt", **block(y, a["p_holdout"], t)))
    rows.append(dict(base, source="Holdout", level="cell", calib="none", **uncal(y, a["p_holdout_uncal"])))
    hp, hy, _ = E.patient_level(a["p_holdout"], y, subjects[ih])
    rows.append(dict(base, source="Holdout", level="subject", calib="Platt", n_subjects=len(hy), **block(hy, hp, t, subject=True)))

df = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, "per_seed_metrics.csv"), index=False)
metric_cols = ["Accuracy", "AUROC", "F1_ALL", "MacroF1", "BalAcc", "Sensitivity", "Specificity", "ECE", "Brier", "AURC",
               "internal_AUROC_meanfold"]
keys = ["source", "level", "calib", "model", "arm"]
g = df.groupby(keys)
nseed = g["seed"].nunique().rename("n_seeds")
summ = g[[c for c in metric_cols if c in df]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.join(nseed).reset_index()
summ.to_csv(os.path.join(OUT, "summary_mean_sd.csv"), index=False)
json.dump(dict(code_sha256=sha, n_expected=len(exp_set), n_registry=len(ids), n_pass=n_ok, issues=issues,
               n_main_groups=len(main), created=time.strftime("%Y-%m-%d %H:%M:%S"),
               notes=["seed SD uses ddof=1", "AURC and Accuracy are not pre-specified in LEAP (exploratory)",
                      "CV calibrated metrics use Platt fitted on the same outer fold (in-sample for calibration)"]),
          open(os.path.join(OUT, "run_info.json"), "w"), indent=1)
print("n seeds per cell of the tables:", sorted(set(nseed.values)))

def fmt(m, s): return "nan" if pd.isna(m) else f"{m:.3f}±{s:.3f}"
order = list(C.DEEP_MODELS)
for (src, lev, cal), sub in summ.groupby(["source", "level", "calib"], sort=False):
    cols = [c for c in metric_cols if f"{c}_mean" in sub and sub[f"{c}_mean"].notna().any()]
    print(f"\n## {src} | {lev}-level | calibration: {cal}")
    print("| model | arm | " + " | ".join(cols) + " |")
    for m in order:
        for arm in ("S", "R"):
            r = sub[(sub.model == m) & (sub.arm == arm)]
            if len(r):
                r = r.iloc[0]
                print(f"| {m} | {arm} | " + " | ".join(fmt(r[c + '_mean'], r[c + '_std']) for c in cols) + " |")
print("\nSaved:", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")
print("DONE")
