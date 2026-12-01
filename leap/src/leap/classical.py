"""Classical models on frozen ImageNet EfficientNet-B0 features (global average pooled, 1280-d).

Same splits, same tuning rule, same registry format as the deep models. Fitted on inner-train only.
Scores saved as logits: LightGBM raw margin; RBF-SVM decision function (no internal Platt).
"""
import json, os, time
import numpy as np
from . import config as C
from .train import REG, run_id, done, registry, _sizes


def extract_features(cache, pretrained=True, device=None, batch=128, out=None):
    import torch, timm
    out = out or C.path("03_Data", "features_b0.npz")
    if os.path.exists(out):
        return np.load(out)["X"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    m = timm.create_model(C.FEATURE_BACKBONE, pretrained=pretrained, num_classes=0).to(dev).eval()
    mean = torch.tensor(C.MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(C.STD, device=dev).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(cache), batch):
            x = torch.from_numpy(np.ascontiguousarray(cache[i:i + batch])).to(dev).permute(0, 3, 1, 2).float() / 255
            feats.append(m((x - mean) / std).float().cpu().numpy())
    X = np.concatenate(feats).astype(np.float32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, X=X)
    return X


def _fit_predict(model, hp, seed, Xtr, ytr, Xs):
    if model == "LightGBM":
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=hp["num_leaves"], learning_rate=hp["learning_rate"],
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                 random_state=seed, n_jobs=-1, verbose=-1)
        clf.fit(Xtr, ytr)
        return [clf.predict(X, raw_score=True) for X in Xs]
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    clf = make_pipeline(StandardScaler(), SVC(C=hp["C"], kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed))
    clf.fit(Xtr, ytr)
    return [clf.decision_function(X) for X in Xs]


def run_classical(X, labels, splits, seeds=C.SEEDS):
    from sklearn.metrics import roc_auc_score, log_loss
    os.makedirs(REG(), exist_ok=True); os.makedirs(C.path("06_Predictions"), exist_ok=True)
    for model in C.CLASSICAL_MODELS:
        for arm in C.ARMS:
            for k in range(C.N_FOLDS):
                f = splits[arm][k]
                itr, iva, ote, hol = (np.array(f["inner_train"]), np.array(f["inner_val"]), np.array(f["outer_test"]), np.array(splits["holdout"]))
                # tuning at seed 42, then extra seeds with the selected setting
                for phase in ("tune", "main"):
                    if phase == "tune":
                        specs = [dict(exp="E0a" if arm == "S" else "E0b", model=model, arm=arm, fold=k, seed=C.TUNE_SEED, hp_idx=h, stain="none") for h in range(4)]
                    else:
                        cand = [e for e in registry() if e["spec"]["model"] == model and e["spec"]["arm"] == arm
                                and e["spec"]["fold"] == k and e["spec"]["exp"] in ("E0a", "E0b")]
                        h = sorted(cand, key=lambda e: (-round(e["inner_val_auroc"], 6), e["inner_val_logloss"]))[0]["spec"]["hp_idx"]
                        specs = [dict(exp="E1" if arm == "S" else "E2", model=model, arm=arm, fold=k, seed=s, hp_idx=h, stain="none") for s in seeds if s != C.TUNE_SEED]
                    for s in specs:
                        if done(s):
                            continue
                        t0 = time.time(); hp = C.GRIDS[model][s["hp_idx"]]
                        zva, zte, zho = _fit_predict(model, hp, s["seed"], X[itr], labels[itr], [X[iva], X[ote], X[hol]])
                        p = 1 / (1 + np.exp(-np.clip(zva, -50, 50)))
                        rid = run_id(s)
                        np.savez_compressed(C.path("06_Predictions", rid + ".npz"), idx_inner_val=iva, idx_outer_test=ote, idx_holdout=hol,
                                            z_inner_val=zva, z_outer_test=zte, z_holdout=zho)
                        e = dict(spec=s, run_id=rid, output_bytes=_sizes(rid, False), hp=hp, inner_val_auroc=float(roc_auc_score(labels[iva], zva)),
                                 inner_val_logloss=float(log_loss(labels[iva], np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
                                 total_sec=time.time() - t0, device="cpu", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                                 note="log-loss on sigmoid of raw score (selection tie-break only)")
                        json.dump(e, open(os.path.join(REG(), rid + ".json"), "w"), indent=1)
                        print(f"{rid}  AUROC_val={e['inner_val_auroc']:.4f}  {e['total_sec']:.0f}s")
