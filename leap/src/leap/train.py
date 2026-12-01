"""Deep-model runs: registry, resume, training with early stopping on inner-validation AUROC, saved logits.

A run is identified by (exp, model, arm, fold, seed, hp_idx, stain). Its registry entry
(08_Logs/registry/<run_id>.json) is written only after weights and logits are saved, so a
present entry means a complete run; anything else restarts that run from scratch.
"""
import json, os, platform, random, time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss
from . import config as C, models as M, data as D

REG = lambda: C.path("08_Logs", "registry")


def run_id(s):
    return f"{s['exp']}__{s['model']}__{s['arm']}{s['fold']}__s{s['seed']}__hp{s['hp_idx']}__{s['stain']}"


def _outputs(rid, deep):
    out = {"npz": C.path("06_Predictions", rid + ".npz")}
    if deep:
        out["pt"] = C.path("05_Checkpoints", rid + ".pt")
    return out


def _sizes(rid, deep):
    return {k: os.path.getsize(p) for k, p in _outputs(rid, deep).items()}


def done(s, verbose=True):
    """A run is complete only if its registry entry exists AND its saved outputs are present and intact.
    Entries written by this version record output sizes, which are compared (fast). Older entries are
    checked by opening the files. A failed check means the run is redone (outputs are overwritten)."""
    rid = run_id(s)
    rp = os.path.join(REG(), rid + ".json")
    if not os.path.exists(rp):
        return False
    deep = s["model"] in C.DEEP_MODELS
    try:
        e = json.load(open(rp))
        paths = _outputs(rid, deep)
        if not all(os.path.exists(p) and os.path.getsize(p) > 0 for p in paths.values()):
            raise IOError("missing output")
        if "output_bytes" in e:
            if _sizes(rid, deep) != e["output_bytes"]:
                raise IOError("size mismatch")
        else:
            d = np.load(paths["npz"])
            assert all(k in d.files for k in ("z_inner_val", "z_outer_test", "z_holdout"))
            if deep:
                torch.load(paths["pt"], map_location="cpu", weights_only=True)
        return True
    except Exception as ex:
        if verbose:
            print(f"Incomplete run, will redo: {rid} ({ex})")
        return False


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _hp(s):
    if s["exp"] == "VITREF":
        return dict(C.VIT_REF), dict(C.VIT_REF)
    fam = C.DEEP_MODELS[s["model"]][1]
    return C.GRIDS[fam][s["hp_idx"]], C.SCHEDULE[fam]


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); out = []
    for x, _ in loader:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()


def _metrics(y, z):
    p = 1 / (1 + np.exp(-z))
    return float(roc_auc_score(y, p)), float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))


def train_run(s, cache, labels, splits, pretrained=True, device=None, num_workers=2, max_batches=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hp, sch = _hp(s)
    f = splits[s["arm"]][s["fold"]]
    itr, iva, ote, hol = (np.array(f["inner_train"]), np.array(f["inner_val"]), np.array(f["outer_test"]), np.array(splits["holdout"]))
    set_seed(s["seed"])
    g = torch.Generator(); g.manual_seed(s["seed"])
    mk = lambda ix, tr: torch.utils.data.DataLoader(
        D.make_dataset(cache, ix, labels[ix], train=tr, hed=(tr and s["stain"] == "hed_aug")),
        batch_size=C.BATCH, shuffle=tr, generator=g if tr else None, num_workers=num_workers,
        pin_memory=dev.type == "cuda", drop_last=tr and len(ix) > C.BATCH,
        worker_init_fn=lambda w: np.random.seed(s["seed"] * 100 + w))
    dl_tr, dl_va = mk(itr, True), mk(iva, False)
    model = M.build(s["model"], pretrained=pretrained).to(dev)
    opt = M.optimizer(model, hp)
    steps = max_batches or len(dl_tr)
    sched = M.scheduler(opt, sch, steps)
    ytr = labels[itr]
    pos_w = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())], device=dev, dtype=torch.float32)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best, best_state, wait, curve, t0 = -1.0, None, 0, [], time.time()
    for ep in range(sch["max_epochs"]):
        model.train(); tl, nb = 0.0, 0
        for b, (x, y) in enumerate(dl_tr):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(dev, non_blocking=True), y.float().to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(x).float().squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched: sched.step()
            tl += loss.item(); nb += 1
        zva = predict(model, dl_va, dev)
        auc, ll = _metrics(labels[iva], zva)
        curve.append(dict(epoch=ep + 1, train_loss=tl / max(1, nb), val_auroc=auc, val_logloss=ll, sec=time.time() - t0))
        if auc > best:
            best, wait, best_ep = auc, 0, ep + 1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= sch["patience"]:
                break
    train_sec = time.time() - t0
    model.load_state_dict(best_state)
    z = {k: predict(model, mk(ix, False), dev) for k, ix in (("inner_val", iva), ("outer_test", ote), ("holdout", hol))}
    auc, ll = _metrics(labels[iva], z["inner_val"])
    rid = run_id(s)
    for d in ("05_Checkpoints", "06_Predictions", "08_Logs/curves"):
        os.makedirs(C.path(d), exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, C.path("05_Checkpoints", rid + ".pt"))
    np.savez_compressed(C.path("06_Predictions", rid + ".npz"), idx_inner_val=iva, idx_outer_test=ote, idx_holdout=hol,
                        **{f"z_{k}": v for k, v in z.items()})
    json.dump(curve, open(C.path("08_Logs", "curves", rid + ".json"), "w"))
    entry = dict(spec=s, run_id=rid, output_bytes=_sizes(rid, True), hp=hp, schedule=sch, best_epoch=best_ep, epochs_run=len(curve),
                 inner_val_auroc=auc, inner_val_logloss=ll, train_sec=train_sec, total_sec=time.time() - t0,
                 device=torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor() or "cpu",
                 torch=torch.__version__, pretrained=pretrained, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(REG(), exist_ok=True)
    tmp = os.path.join(REG(), rid + ".json.tmp")
    json.dump(entry, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(REG(), rid + ".json"))
    return entry


# ---------------- run enumeration ----------------
def registry():
    if not os.path.isdir(REG()):
        return []
    """Registry entries of complete runs only (see done())."""
    out = []
    for f in sorted(os.listdir(REG())):
        if f.endswith(".json"):
            e = json.load(open(os.path.join(REG(), f)))
            if done(e["spec"], verbose=False):
                out.append(e)
    return out


def selected_hp(model, arm, fold, reg=None):
    """Tuning selection: max inner-val AUROC, tie-break min log-loss. Requires all 4 settings complete."""
    exp = "E0a" if arm == "S" else "E0b"
    cand = [e for e in (reg or registry()) if e["spec"]["exp"] == exp and e["spec"]["model"] == model
            and e["spec"]["arm"] == arm and e["spec"]["fold"] == fold]
    if len(cand) < 4:
        return None
    return sorted(cand, key=lambda e: (-round(e["inner_val_auroc"], 6), e["inner_val_logloss"]))[0]["spec"]["hp_idx"]


def block_specs(block, reg=None):
    """Blocks: E0a, E0b (tuning, seed 42), E1, E2 (main, extra seeds), E3 (stain), VITREF."""
    sp, deep = [], list(C.DEEP_MODELS)
    if block in ("E0a", "E0b"):
        arm = "S" if block == "E0a" else "R"
        for m in deep:
            for k in range(C.N_FOLDS):
                for h in range(4):
                    sp.append(dict(exp=block, model=m, arm=arm, fold=k, seed=C.TUNE_SEED, hp_idx=h, stain="none"))
    elif block in ("E1", "E2", "E3"):
        arms = ["S"] if block == "E1" else ["R"] if block == "E2" else C.ARMS
        models = C.STAIN_MODELS if block == "E3" else deep
        seeds = C.SEEDS if block == "E3" else [s for s in C.SEEDS if s != C.TUNE_SEED]
        stains = C.STAIN_CONDITIONS if block == "E3" else ["none"]
        for m in models:
            for arm in arms:
                for k in range(C.N_FOLDS):
                    h = selected_hp(m, arm, k, reg)
                    if h is None:
                        raise RuntimeError(f"Tuning incomplete for {m} {arm}{k}; run E0a/E0b first")
                    for st in stains:
                        for s in seeds:
                            sp.append(dict(exp=block, model=m, arm=arm, fold=k, seed=s, hp_idx=h, stain=st))
    elif block == "VITREF":
        for k in range(C.N_FOLDS):
            sp.append(dict(exp="VITREF", model="ViT-Tiny", arm="S", fold=k, seed=C.TUNE_SEED, hp_idx=-1, stain="none"))
    else:
        raise ValueError(block)
    return sp


def run_block(block, caches, labels, splits, models=None, max_hours=None, **kw):
    """caches: dict stain-variant -> array ('raw' for none/hed_aug, 'macenko' for macenko)."""
    t0, reg = time.time(), registry()
    specs = [s for s in block_specs(block, reg) if models is None or s["model"] in models]
    todo = [s for s in specs if not done(s)]
    print(f"{block}: {len(specs)} runs, {len(specs) - len(todo)} complete, {len(todo)} to do")
    for i, s in enumerate(todo):
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            print("Budget reached; stopping cleanly."); break
        cache = caches["macenko" if s["stain"] == "macenko" else "raw"]
        e = train_run(s, cache, labels, splits, **kw)
        print(f"[{i + 1}/{len(todo)}] {e['run_id']}  AUROC_val={e['inner_val_auroc']:.4f}  ep={e['best_epoch']}/{e['epochs_run']}  {e['total_sec'] / 60:.1f} min")
