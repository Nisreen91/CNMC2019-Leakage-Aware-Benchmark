"""Data: integrity check, extraction, manifest, deterministic 224x224 cache, stain variants, dataset."""
import csv, glob, hashlib, json, os, re, zipfile
import numpy as np
from PIL import Image
from . import config as C

UID = re.compile(r"UID_([A-Za-z]?\d+)_")


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify_and_extract(zip_path=C.ZIP_PATH, dest=None, check_hash=True):
    """Verify the archive hash, then extract training folds and preliminary set (final-phase set excluded)."""
    dest = dest or os.path.join(C.LOCAL, "raw")
    if check_hash:
        h = sha256(zip_path)
        if h != C.ZIP_SHA256:
            raise RuntimeError(f"Dataset hash mismatch: {h}")
    marker = os.path.join(dest, ".extracted")
    if not os.path.exists(marker):
        with zipfile.ZipFile(zip_path) as z:
            members = [n for n in z.namelist() if "/training_data/" in n or "/validation_data/" in n]
            z.extractall(dest, members=members)
        open(marker, "w").write("ok")
    return dest


def build_manifest(raw):
    """One row per cell: idx, path, subject, label (1 = ALL), split ('dev' or 'holdout'), fold (dev only)."""
    rows = []
    for fp in sorted(glob.glob(os.path.join(raw, "**", "training_data", "fold_*", "*", "*.bmp"), recursive=True)):
        parts = fp.replace("\\", "/").split("/")
        cls = parts[-2].lower()
        if cls not in ("all", "hem"):
            continue
        rows.append(dict(path=fp, subject=UID.search(os.path.basename(fp)).group(1),
                         label=1 if cls == "all" else 0, split="dev", fold=int(parts[-3].split("_")[1])))
    csvp = glob.glob(os.path.join(raw, "**", "C-NMC_test_prelim_phase_data_labels.csv"), recursive=True)[0]
    imgdir = os.path.join(os.path.dirname(csvp), "C-NMC_test_prelim_phase_data")
    for r in csv.DictReader(open(csvp)):
        rows.append(dict(path=os.path.join(imgdir, r["new_names"]), subject=UID.search(r["Patient_ID"]).group(1),
                         label=int(r["labels"]), split="holdout", fold=-1))
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows


def check_manifest(rows):
    dev = [r for r in rows if r["split"] == "dev"]
    ho = [r for r in rows if r["split"] == "holdout"]
    sd, sh = {r["subject"] for r in dev}, {r["subject"] for r in ho}
    fold_subj = [{r["subject"] for r in dev if r["fold"] == k} for k in range(3)]
    summary = dict(dev_cells=len(dev), dev_subjects=len(sd), holdout_cells=len(ho), holdout_subjects=len(sh),
                   dev_holdout_overlap=len(sd & sh),
                   fold_overlap=[len(fold_subj[i] & fold_subj[j]) for i in range(3) for j in range(i + 1, 3)],
                   mixed_label_subjects=sum(len({r["label"] for r in rows if r["subject"] == s}) > 1 for s in sd | sh))
    if not os.environ.get("LEAP_SMOKE"):
        assert summary["dev_cells"] == 10661 and summary["holdout_cells"] == 1867, summary
        assert summary["dev_subjects"] == 73 and summary["holdout_subjects"] == 28, summary
    assert summary["dev_holdout_overlap"] == 0 and summary["fold_overlap"] == [0, 0, 0], summary
    return summary


def save_or_check_manifest(rows, out=None):
    """Store the manifest (without absolute paths) once; later sessions must reproduce it exactly."""
    out = out or C.path("03_Data", "manifest.csv")
    keys = ["idx", "rel", "subject", "label", "split", "fold"]
    lines = [",".join(keys)] + [",".join(str(x) for x in (r["idx"], os.path.basename(r["path"]), r["subject"], r["label"], r["split"], r["fold"])) for r in rows]
    text = "\n".join(lines) + "\n"
    if os.path.exists(out):
        if open(out).read() != text:
            raise RuntimeError("Manifest differs from the stored manifest")
    else:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w").write(text)
    return out


def _load_resized(p):
    return np.asarray(Image.open(p).convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), dtype=np.uint8)


def build_cache(rows, variant="raw", ref=None):
    """uint8 array N x 224 x 224 x 3 on local disk. variant: 'raw' or 'macenko' (needs ref)."""
    out = os.path.join(C.LOCAL, f"cache_{variant}.npy")
    if os.path.exists(out):
        return np.load(out, mmap_mode="r")
    os.makedirs(C.LOCAL, exist_ok=True)
    arr = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.uint8, shape=(len(rows), C.IMG_SIZE, C.IMG_SIZE, 3))
    fails = 0
    for r in rows:
        im = _load_resized(r["path"])
        if variant == "macenko":
            im2 = macenko_normalize(im, ref)
            fails += im2 is None
            im = im if im2 is None else im2
        arr[r["idx"]] = im
    arr.flush(); del arr
    os.replace(out + ".tmp", out)
    if variant == "macenko":
        json.dump(dict(fallback_to_raw=int(fails)), open(os.path.join(C.LOCAL, "macenko_stats.json"), "w"))
    return np.load(out, mmap_mode="r")


# ---------- stain handling (cells on black background: background is masked out) ----------
def _mask(im):
    return im.max(axis=2) > 20


def _stain_matrix(im, Io=240, alpha=1, beta=0.15):
    m = _mask(im)
    px = im[m].astype(np.float64)
    if len(px) < 50:
        return None
    od = -np.log((px + 1) / Io)
    od = od[(od > beta).all(axis=1)]
    if len(od) < 50:
        return None
    _, V = np.linalg.eigh(np.cov(od.T))
    V = V[:, [1, 2]]
    th = od @ V
    phi = np.arctan2(th[:, 1], th[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = V @ np.array([np.cos(lo), np.sin(lo)])
    v2 = V @ np.array([np.cos(hi), np.sin(hi)])
    HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    HE = HE * np.sign(HE.sum(axis=0, keepdims=True))
    return HE / np.linalg.norm(HE, axis=0, keepdims=True)


def _concentrations(im, HE, Io=240):
    od = -np.log((im.reshape(-1, 3).astype(np.float64) + 1) / Io)
    return np.linalg.lstsq(HE, od.T, rcond=None)[0]


def macenko_reference(rows, n=200, seed=C.SPLIT_SEED):
    """Reference stain matrix and max concentrations from development images only."""
    rng = np.random.default_rng(seed)
    dev = [r for r in rows if r["split"] == "dev"]
    Hs, Cs = [], []
    for r in rng.choice(dev, size=min(n, len(dev)), replace=False):
        im = _load_resized(r["path"])
        HE = _stain_matrix(im)
        if HE is None:
            continue
        Cm = _concentrations(im, HE)[:, _mask(im).reshape(-1)]
        Hs.append(HE); Cs.append(np.percentile(Cm, 99, axis=1))
    ref = dict(HE=np.median(np.stack(Hs), axis=0).tolist(), maxC=np.median(np.stack(Cs), axis=0).tolist(), n=len(Hs))
    return ref


def macenko_normalize(im, ref, Io=240):
    HE = _stain_matrix(im)
    if HE is None:
        return None
    m = _mask(im).reshape(-1)
    Cn = _concentrations(im, HE)
    maxC = np.percentile(Cn[:, m], 99, axis=1)
    Cn = Cn * (np.array(ref["maxC"]) / np.maximum(maxC, 1e-6))[:, None]
    out = Io * np.exp(-np.array(ref["HE"]) @ Cn)
    out = np.clip(out, 0, 255).T.reshape(im.shape)
    out[~m.reshape(im.shape[:2])] = im[~m.reshape(im.shape[:2])]
    return out.astype(np.uint8)


def hed_augment(im, rng, sigma=0.05, bias=0.05):
    """HED stain augmentation (random scale/shift per channel), cell pixels only."""
    from skimage.color import rgb2hed, hed2rgb
    m = _mask(im)
    hed = rgb2hed(im)
    a = rng.uniform(1 - sigma, 1 + sigma, 3); b = rng.uniform(-bias, bias, 3)
    out = np.clip(hed2rgb(hed * a + b) * 255, 0, 255).astype(np.uint8)
    out[~m] = im[~m]
    return out


# ---------- torch dataset ----------
def make_dataset(cache, indices, labels, train, hed=False):
    import torch
    from torch.utils.data import Dataset
    import torchvision.transforms.v2 as T

    norm = T.Normalize(C.MEAN, C.STD)
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15),
                     T.ColorJitter(0.05, 0.05, 0.05)])

    class DS(Dataset):
        def __len__(self):
            return len(indices)

        def __getitem__(self, i):
            im = np.array(cache[indices[i]])
            if train and hed:
                im = hed_augment(im, np.random.default_rng(torch.randint(0, 2**31 - 1, (1,)).item()))
            x = torch.from_numpy(im).permute(2, 0, 1)
            if train:
                x = aug(x)
            x = norm(x.float() / 255.0)
            return x, int(labels[i])

    return DS()
