"""Figure 1: LEAP evaluation framework.

Schematic only (no data are read). Plain rectangular boxes, white background, two accent colors
(arm S blue, arm R orange), dashed grey for the independent hold-out pathway. Minimum font size 8 pt
at the printed width of 180 mm.
Contrast definitions follow the manuscript (Table 3 caption, Section 3.6):
  Inflation = CV AUROC (arm R) - CV AUROC (arm S)
  Optimism gap = CV AUROC - hold-out AUROC, within an arm
  Hold-out effect = hold-out AUROC (arm R) - hold-out AUROC (arm S)
Usage: python3 scripts/make_figure1.py <out_dir>
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "svg.fonttype": "path",
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})

INK, GREY, LINE = "#1A1A1A", "#4D4D4D", "#333333"
S_COL, R_COL, HO_COL = "#1F5A96", "#B5561B", "#5A5A5A"
W, H = 180.0, 112.0                                  # mm, Scientific Reports double-column width
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
FT, FB, FS = 12.0, 8.8, 8.0                          # title, box titles, body (pt); nothing below 8 pt
LW = 0.8
LH = 3.6                                             # line pitch for 8-pt text (mm)

def box(x, y, w, h, ec=LINE, ls="-", lw=LW):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ec, lw=lw, ls=ls, zorder=2))

def txt(x, y, s, size=FS, color=INK, bold=False, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight="bold" if bold else "normal", zorder=5, **kw)

def lines(x, ytop, items):
    """items: (text, size, color, bold); stacked downward from ytop with a fixed pitch."""
    y = ytop
    for t, size, color, bold in items:
        txt(x, y, t, size, color, bold); y -= LH + (0.5 if size > FS else 0)

def arrow(p0, p1, color=LINE, ls="-", lw=LW, style="-|>", ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=3, joinstyle="miter", capstyle="butt"))

def polyline(pts, color=LINE, ls="-", lw=LW):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=3, solid_capstyle="butt")

# ---------------- title ----------------
txt(W / 2, 107.0, "LEAP Evaluation Framework", FT, bold=True)

# ---------------- rows ----------------
yS, yR, bh = 72.0, 44.0, 20.0
AX0, AW, TX0, TW = 38.0, 38.0, 80.0, 38.0            # arm boxes and training boxes

# development set
box(2, 49, 33, 18)
lines(18.5, 62.5, [("Development set", FB, INK, True), ("10,661 cells", FS, GREY, False),
                   ("73 subjects · 3 folds", FS, GREY, False)])
polyline([(35, 58), (36.5, 58), (36.5, yS)]); arrow((36.5, yS), (AX0, yS))
polyline([(36.5, 58), (36.5, yR)]); arrow((36.5, yR), (AX0, yR))

for y, col, name, sub1, sub2 in [(yS, S_COL, "S", "Subject-disjoint folds", ["No subject shared", "between folds"]),
                                 (yR, R_COL, "R", "Random image-level folds", ["Subjects can span folds"])]:
    box(AX0, y - bh / 2, AW, bh, ec=col, lw=1.0)
    items = [("Arm " + name, FB, col, True), (sub1, FS, INK, False)] + [(t, FS, GREY, False) for t in sub2]
    lines(AX0 + AW / 2, y + (6.0 if len(sub2) == 2 else 4.2), items)
    arrow((AX0 + AW, y), (TX0, y), color=col)
    box(TX0, y - bh / 2, TW, bh, ec=col, lw=1.0)
    lines(TX0 + TW / 2, y + 4.2, [("Train and calibrate (" + name + ")", FB, col, True),
                                  ("Platt scaling", FS, GREY, False), ("Youden threshold", FS, GREY, False)])

# shared-rules bracket over arms and training
bx0, bx1 = AX0, TX0 + TW
polyline([(bx0, 83.5), (bx0, 85.5), (bx1, 85.5), (bx1, 83.5)], color=GREY, lw=0.6)
txt((bx0 + bx1) / 2, 92.6, "Shared modeling rules with separate training and calibration", FB, INK, bold=True)
txt((bx0 + bx1) / 2, 88.8, "7 standard models · nested tuning · 5 training seeds", FS, GREY)

# ---------------- 2x2 contrast matrix (AUROC) ----------------
mx0, sw, cw = 124.0, 5.0, 22.0                      # matrix left edge, arm strip width, cell width
c1, c2 = mx0 + sw, mx0 + sw + cw                     # CV column x0, hold-out column x0
for y, col in [(yS, S_COL), (yR, R_COL)]:
    arrow((TX0 + TW, y), (mx0, y), color=col)
yb, yt = yR - 14, yS + 14                            # matrix bottom/top (rows aligned with arms)
hh = 9.0                                             # header height
ax.add_patch(Rectangle((mx0, yb), sw + 2 * cw, yt - yb, fc="none", ec=LINE, lw=LW, zorder=4))
ax.add_patch(Rectangle((c1, yt), 2 * cw, hh, fc="none", ec=LINE, lw=LW, zorder=4))
polyline([(c1, yb), (c1, yt)]); polyline([(c2, yb), (c2, yt + hh)])
polyline([(mx0, (yb + yt) / 2), (c2 + cw, (yb + yt) / 2)])
txt(c1 + cw / 2, yt + 6.1, "Internal CV", FB, bold=True)
txt(c1 + cw / 2, yt + 2.5, "AUROC", FS, GREY)
txt(c2 + cw / 2, yt + 6.1, "Hold-out", FB, bold=True)
txt(c2 + cw / 2, yt + 2.5, "AUROC", FS, GREY)
txt(mx0 + sw / 2, yS, "Arm S", FS, S_COL, bold=True, rotation=90)
txt(mx0 + sw / 2, yR, "Arm R", FS, R_COL, bold=True, rotation=90)
for y, col, a in [(yS, S_COL, "S"), (yR, R_COL, "R")]:
    txt(c1 + cw / 2 - 2.5, y, r"$\mathrm{CV}_{\mathrm{%s}}$" % a, 12.5, col)
    txt(c2 + cw / 2 - 2.5, y, r"$\mathrm{HO}_{\mathrm{%s}}$" % a, 12.5, col)
# vertical contrasts across arms (inside each column, right side) with definitions under the matrix
for x0, name, eq in [(c1, "Inflation", r"$=\mathrm{CV}_{\mathrm{R}}-\mathrm{CV}_{\mathrm{S}}$"),
                     (c2, "Hold-out effect", r"$=\mathrm{HO}_{\mathrm{R}}-\mathrm{HO}_{\mathrm{S}}$")]:
    vx = x0 + cw - 4.0
    arrow((vx, yS - 4.0), (vx, yR + 4.0), style="<|-|>", color=LINE, lw=0.7, ms=6)
    txt(x0 + cw / 2, yb - 3.2, name, FS, INK, bold=True)
    txt(x0 + cw / 2, yb - 7.2, eq, FS + 0.6, INK)
# optimism gap (within each arm): horizontal contrast between the columns, above the header
gy = yt + hh + 3.0
arrow((c1 + cw / 2, gy), (c2 + cw / 2, gy), style="<|-|>", color=LINE, lw=0.7, ms=6)
txt(c1 + cw, gy + 3.1, "Optimism gap = CV \u2212 HO (each arm)", FS, INK)

# ---------------- independent hold-out set and pathway to both arms ----------------
box(2, 2, 33, 30, ec=HO_COL, ls=(0, (3.5, 2)), lw=0.9)
lines(18.5, 28.6, [("Independent", FB, INK, True), ("hold-out set", FB, INK, True),
                   ("1,867 cells", FS, GREY, False), ("28 subjects", FS, GREY, False), ("Never used for training,", FS, GREY, False),
                   ("tuning, calibration", FS, GREY, False), ("or thresholds", FS, GREY, False)])
dash = (0, (3.5, 2))
hx = c2 + cw + 4.0                                     # vertical feeder right of the matrix
polyline([(35, 5.0), (hx, 5.0), (hx, yS)], color=HO_COL, ls=dash, lw=0.9)
for y in (yS, yR):
    polyline([(hx, y), (c2 + cw + 1.8, y)], color=HO_COL, ls="-", lw=0.9)
    arrow((c2 + cw + 1.9, y), (c2 + cw + 0.3, y), color=HO_COL, lw=0.9, ms=6)
txt(hx - 1.2, 7.8, "Scored by the fitted models of both arms", FS, HO_COL, ha="right")

# ---------------- reliability on unseen subjects ----------------
box(AX0, 13, bx1 - AX0, 14, ec=GREY, lw=0.7)
lines((AX0 + bx1) / 2, 23.4, [("Reliability on unseen subjects", FB, INK, True),
                              ("Calibration and threshold fitted on development data,", FS, GREY, False),
                              ("assessed on the hold-out set", FS, GREY, False)])

for ext, kw in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
    fig.savefig(os.path.join(OUT, f"Figure1_LEAP_framework.{ext}"), facecolor="white", **kw)

# overflow check: every text must lie inside the canvas
fig.canvas.draw(); r = fig.canvas.get_renderer(); bb = fig.bbox
bad = [t.get_text() for t in ax.texts if not bb.contains(*t.get_window_extent(r).p0) or not bb.contains(*t.get_window_extent(r).p1)]
print("texts outside canvas:", bad)
print("min font size (pt):", min(t.get_fontsize() for t in ax.texts))
print("saved", OUT)
