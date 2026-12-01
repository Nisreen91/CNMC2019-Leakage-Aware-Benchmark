"""Figure 1 (LEAP framework), as in the revised manuscript.

Usage:  python3 scripts/make_figure1.py <C-NMC_Leukemia.zip> outputs/03_Data/manifest.csv <out_dir>
Outputs: Figure1.png (600 dpi), Figure1.pdf, Figure1.svg (editable text), Figure1_cells_used.txt.

The dataset archive (TCIA, CC BY 3.0) is not part of this repository; its SHA-256 is checked first.
Font: Arial is requested first; where Arial is not installed, Liberation Sans (metrically identical to Arial) is used.

Cell images are real C-NMC 2019 images, shown unaltered apart from cropping (original black background kept).
Selection rule, no hand-picking: for each split and class, draw subjects with numpy default_rng(2019) and take the
first image (by file name) of each of the first k drawn subjects (development: 3 ALL and 3 Normal; hold-out: 2 ALL
and 2 Normal). Hold-out images are resolved exactly as leap/src/leap/data.py builds the manifest, and each one is
checked against the challenge labels file and the manifest. Counts are computed from the manifest.
"""
import io, sys, os, zipfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image

ZIP, MANIFEST, OUT = sys.argv[1:4]
import hashlib
ZIP_SHA256 = "8f7b7ac42a6d4861a761121e3c78f32c8c93f53d69fabd74c92b3b708161bccd"   # leap/src/leap/config.py
_h = hashlib.sha256()
with open(ZIP, "rb") as _f:
    for _b in iter(lambda: _f.read(1 << 20), b""):
        _h.update(_b)
assert _h.hexdigest() == ZIP_SHA256, "dataset archive hash mismatch"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42})

# ---------------- data facts (computed) ----------------
m = pd.read_csv(MANIFEST)
dev, hol = m[m.split == "dev"], m[m.split == "holdout"]
N_DEV, S_DEV, N_HOL, S_HOL = len(dev), dev.subject.nunique(), len(hol), hol.subject.nunique()
assert (N_DEV, S_DEV, N_HOL, S_HOL) == (10661, 73, 1867, 28)

# ---------------- real cell images ----------------
z = zipfile.ZipFile(ZIP)
dev_paths = {n.split("/")[-1]: n for n in z.namelist() if n.endswith(".bmp") and "/training_data/" in n}
# Hold-out images are resolved exactly as leap/src/leap/data.py builds the manifest: the folder
# C-NMC_test_prelim_phase_data next to C-NMC_test_prelim_phase_data_labels.csv (final-phase set excluded).
LAB_CSV = [n for n in z.namelist() if n.endswith("/C-NMC_test_prelim_phase_data_labels.csv")]
assert len(LAB_CSV) == 1, LAB_CSV
HOL_DIR = LAB_CSV[0].rsplit("/", 1)[0] + "/C-NMC_test_prelim_phase_data/"
hol_labels = pd.read_csv(io.BytesIO(z.read(LAB_CSV[0]))).set_index("new_names")
hol_paths = {n[len(HOL_DIR):]: n for n in z.namelist() if n.startswith(HOL_DIR) and n.endswith(".bmp")}
assert "/C-NMC_test_final_phase_data/" not in HOL_DIR


def pick(df, paths, k):
    rng = np.random.default_rng(2019); out = {}
    for lab in (1, 0):
        d = df[df.label == lab]
        subj = rng.choice(sorted(d.subject.astype(str).unique()), 6, replace=False)[:k]
        ims = []
        for s in subj:
            rel = d[d.subject.astype(str) == s].sort_values("rel").iloc[0].rel
            im = np.asarray(Image.open(io.BytesIO(z.read(paths[rel]))).convert("RGB"))
            ys, xs = np.where(im.max(axis=2) > 0)                     # crop around the segmented cell
            c, r = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
            h = int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.60)
            ims.append((rel, s, im[max(0, r - h):r + h, max(0, c - h):c + h]))
        out[lab] = ims
    return out


cells_dev, cells_hol = pick(dev, dev_paths, 3), pick(hol, hol_paths, 2)
for lab in (1, 0):                       # cross-check each hold-out image against the challenge labels CSV and the manifest
    for rel, s, _ in cells_hol[lab]:
        r = hol_labels.loc[rel]
        assert int(r["labels"]) == lab and f"UID_{s}_" in r["Patient_ID"], (rel, s, dict(r))
        mrow = hol[hol.rel == rel].iloc[0]
        assert str(mrow.subject) == s and int(mrow.label) == lab

# ---------------- style ----------------
INK, SUB = "#111111", "#333333"
C = dict(data=("#D5E5F4", "#5F8FBF"), S=("#D3ECDA", "#4E9A66"), R=("#FADCC4", "#CF7F45"),
         proto=("#DEE3F6", "#6F7FBE"), cal=("#EEDAEE", "#9C66A0"), assess=("#D6E9F1", "#5D97B3"),
         hold=("#E6E0F6", "#6A58AD"))
SUBJ = ["#3F86C9", "#9461BE", "#E3A126", "#3E9F7C", "#D9605F", "#6B7D96"]   # one color = one subject
ARROW = "#5E6678"
FS = dict(h1=10.5, h2=9.0, body=8.0, small=7.8)

W, H = 180, 200                                                       # mm (Scientific Reports double column)
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, key, lw=1.1, ls="-", r=3.0, z=1, fc=None):
    f, e = C[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc or f, ec=e, lw=lw, ls=ls, zorder=z))


def text(x, y, t, size, bold=False, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, t, fontsize=size, weight="bold" if bold else "normal", color=color, ha=ha, va=va, zorder=6, **kw)


def arrow(x0, y0, x1, y1, color=ARROW, ls="-", lw=1.3, ms=9):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=ms, shrinkA=0, shrinkB=0))


def tiles(cells, x0, y0, size, gap, label_y):
    """Draw ALL tiles then Normal tiles, with a class label under each group. Returns right edge."""
    x = x0
    for lab, name in [(1, "ALL"), (0, "Normal")]:
        gx = x
        for rel, s, im in cells[lab]:
            ax.imshow(im, extent=(x, x + size, y0, y0 + size), zorder=3, interpolation="lanczos")
            x += size + gap
        text((gx + x - gap) / 2, label_y, name, FS["body"], bold=True)
        x += gap * 2.2
    return x


# ================= Row 1: data =================
M = 4                                                     # outer margin
DX, DW = M, 100                                           # development panel
HX, HW = DX + DW + 4, W - M - (DX + DW + 4)               # hold-out panel
y1, h1 = 157, 40
box(DX, y1, DW, h1, "data")
text(DX + DW / 2, y1 + h1 - 5.2, "C-NMC 2019 development set", FS["h1"], bold=True)
text(DX + DW / 2, y1 + h1 - 10.8, f"{N_DEV:,} cells · {S_DEV} subjects · 3 official folds", FS["body"], color=SUB)
ts, tg = 13.5, 1.6
tot = 6 * ts + 4 * tg + 2 * tg * 2.2
tiles(cells_dev, DX + (DW - tot) / 2, y1 + 7.6, ts, tg, y1 + 4.0)

box(HX, y1, HW, h1, "hold", lw=1.6, ls=(0, (4, 2)))
text(HX + HW / 2, y1 + h1 - 7.0, "Independent Subject-Disjoint\nHold-out Set", FS["h2"] + 0.5, bold=True, linespacing=1.1)
text(HX + HW / 2, y1 + h1 - 14.4, f"{N_HOL:,} cells · {S_HOL} subjects", FS["body"], color=SUB)
hs, hg = ts, tg                                          # same tile size as development
toth = 4 * hs + 2 * hg + 2 * hg * 2.2
tiles(cells_hol, HX + (HW - toth) / 2, y1 + 7.6, hs, hg, y1 + 4.0)

# ================= Row 2: two arms =================
MW = 141                                                  # main column width (rows 2 to 4)
AW, AG = (MW - 4) / 2, 4
xS, xR = M, M + AW + AG
y2, h2 = 105, 43
cxS, cxR = xS + AW / 2, xR + AW / 2
# split arrow from the development panel
ax.plot([DX + DW / 2] * 2, [y1, y1 - 3.4], color=ARROW, lw=1.3, zorder=4)
ax.plot([cxS, cxR], [y1 - 3.4, y1 - 3.4], color=ARROW, lw=1.3, zorder=4)
arrow(cxS, y1 - 3.4, cxS, y2 + h2); arrow(cxR, y1 - 3.4, cxR, y2 + h2)

assign_S = [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]]     # each subject in one fold only
assign_R = [[0, 3, 4, 2], [1, 5, 0, 4], [2, 1, 3, 5]]     # each subject's cells spread over folds
for x, key, ttl, sub, assign in [(xS, "S", "Arm S", "subject-disjoint folds", assign_S),
                                 (xR, "R", "Arm R", "random image-level folds", assign_R)]:
    box(x, y2, AW, h2, key)
    text(x + AW / 2, y2 + h2 - 5.4, ttl, FS["h1"] + 0.5, bold=True)
    text(x + AW / 2, y2 + h2 - 10.6, sub, FS["body"], color=SUB)
    fw, fg = 19.0, 3.2
    fx0 = x + (AW - 3 * fw - 2 * fg) / 2
    for f in range(3):
        fx = fx0 + f * (fw + fg)
        ax.add_patch(FancyBboxPatch((fx, y2 + 7.2), fw, fw, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec=C[key][1], lw=1.0, zorder=2))
        for k, sc in enumerate(assign[f]):
            cx = fx + fw * (0.29 if k % 2 == 0 else 0.71); cy = y2 + 7.2 + fw * (0.71 if k < 2 else 0.29)
            ax.add_patch(Circle((cx, cy), 3.1, fc=SUBJ[sc], ec="white", lw=0.6, zorder=3))
        text(fx + fw / 2, y2 + 3.6, f"Fold {f + 1}", FS["small"] + 0.3, bold=True, color=SUB)

# overlap labels under each arm (subject colors are explained in the figure caption)
y3, h3 = 62, 35                                           # row 3 position
ly = y2 - 2.9
text(cxS, ly, "No subject overlap", FS["body"], bold=True, color=C["S"][1])
text(cxR, ly, "Possible subject overlap", FS["body"], bold=True, color=C["R"][1])

# ================= Row 3: shared protocol (run separately per arm) =================
box(M, y3, MW, h3, "proto")
text(M + MW / 2, y3 + h3 - 5.0, "Shared Modeling & Training Protocol", FS["h1"], bold=True)
text(M + MW / 2, y3 + h3 - 10.0, "identical settings · trained separately for Arm S and Arm R", FS["small"] + 0.3, color=SUB)
cw, cg = 43.5, 2.6
cx0 = M + (MW - 3 * cw - 2 * cg) / 2
for i, (t, b) in enumerate([("Classical ML", "LightGBM · RBF-SVM\non frozen EfficientNet-B0\nfeatures"), ("CNNs", "EfficientNet-B0 · B1\nConvNeXt-Tiny"), ("Transformers", "ViT-Tiny · Swin-Tiny")]):
    x = cx0 + i * (cw + cg)
    ax.add_patch(FancyBboxPatch((x, y3 + 6.0), cw, 16.6, boxstyle="round,pad=0,rounding_size=2", fc="white", ec=C["proto"][1], lw=0.9, zorder=2))
    text(x + cw / 2, y3 + 19.2, t, FS["h2"], bold=True)
    bl = b.split("\n")                                  # fixed line pitch so all three boxes match
    for j, ln in enumerate(bl):
        text(x + cw / 2, y3 + 11.6 + (len(bl) - 1) * 1.6 - j * 3.2, ln, FS["small"] + 0.2, color=SUB)
text(M + MW / 2, y3 + 2.9, "7 models · nested tuning · 5 training seeds", FS["small"] + 0.3, bold=True, color=SUB)
arrow(cxS, ly - 2.0, cxS, y3 + h3, color=C["S"][1], lw=1.6); arrow(cxR, ly - 2.0, cxR, y3 + h3, color=C["R"][1], lw=1.6)

# ================= Row 4: calibration & classification =================
y4, h4 = 35, 21
box(M, y4, MW, h4, "cal")
text(M + MW / 2, y4 + h4 - 5.0, "Post-hoc Calibration & Classification", FS["h1"], bold=True)
for i, (t, b) in enumerate([("Platt scaling", "per fold model, fitted\non its outer fold"), ("Youden threshold", "on pooled out-of-fold\ndevelopment predictions"),
                            ("Fold ensemble", "mean of the three\nfold models")]):
    xc = M + MW / 2 + (i - 1) * 48
    text(xc, y4 + 10.3, t, FS["h2"], bold=True)
    text(xc, y4 + 4.4, b, FS["small"], color=SUB, linespacing=1.15)
for xc, key in [(cxS, "S"), (cxR, "R")]:
    arrow(xc, y3, xc, y4 + h4, color=C[key][1], lw=1.6)
    text(xc + 2.0, (y3 + y4 + h4) / 2, key, FS["small"] + 0.6, bold=True, color=C[key][1], ha="left")

# ================= Row 5: assessment =================
y5, h5 = 3, 27
box(M, y5, W - 2 * M, h5, "assess")
text(W / 2, y5 + h5 - 4.6, "Leakage & Reliability Assessment", FS["h1"], bold=True)
cols = [("Leakage", "CV inflation · optimism gap\nhold-out effect"),
        ("Reliability", "discrimination\nBrier score · ECE\nthreshold metrics"),
        ("Levels", "cell level\nsubject level"),
        ("Statistics & Robustness", "paired bootstrap over\nsubjects and seeds + Holm\nstain ablation")]
colw = (W - 2 * M) / 4
for i, (t, b) in enumerate(cols):
    xc = M + colw * (i + 0.5)
    text(xc, y5 + h5 - 10.4, t, FS["h2"], bold=True)
    text(xc, y5 + 7.4, b, FS["small"], color=SUB, linespacing=1.2)
    if i:
        ax.plot([M + colw * i] * 2, [y5 + 2.5, y5 + h5 - 8], color=C["assess"][1], lw=0.6)
for xc, key in [(cxS, "S"), (cxR, "R")]:
    arrow(xc, y4, xc, y5 + h5, color=C[key][1], lw=1.6)
    text(xc + 2.0, (y4 + y5 + h5) / 2, key, FS["small"] + 0.6, bold=True, color=C[key][1], ha="left")

# ================= hold-out pathway =================
px = (M + MW + W - M) / 2
arrow(px, y1, px, y5 + h5, color=C["hold"][1], ls=(0, (4, 2.2)), lw=2.0, ms=11)
for yc, t in [((y2 + y2 + h2) / 2, "Independent\nevaluation only"),
              ((y3 + y3 + h3) / 2 - 2, "never used for\ntraining, tuning,\nearly stopping,\ncalibration or\nthreshold fitting"),
              ((y4 + y4 + h4) / 2, "scored once by\nthe frozen models")]:
    lines = t.count("\n") + 1
    bh = 4.1 * lines + 2.4
    ax.add_patch(FancyBboxPatch((px - 14.5, yc - bh / 2), 29, bh, boxstyle="round,pad=0,rounding_size=2",
                                fc="white", ec=C["hold"][1], lw=1.0, zorder=6))
    text(px, yc, t, FS["small"], bold=t.startswith("Independent"), color=C["hold"][1], linespacing=1.2)
    ax.texts[-1].set_zorder(7)

for ext, kw in [("png", dict(dpi=600)), ("pdf", {}), ("svg", {})]:
    fig.savefig(os.path.join(OUT, f"Figure1.{ext}"), facecolor="white", **kw)
with open(os.path.join(OUT, "Figure1_cells_used.txt"), "w") as f:
    for split, cells in [("development", cells_dev), ("hold-out", cells_hol)]:
        for lab, name in [(1, "ALL"), (0, "Normal")]:
            for rel, s, _ in cells[lab]:
                src = (HOL_DIR + rel + "\t(challenge ID " + hol_labels.loc[rel, "Patient_ID"] + ")") if split == "hold-out" else dev_paths[rel]
                f.write(f"{split}\t{name}\tsubject {s}\t{src}\n")
print("saved", OUT)
