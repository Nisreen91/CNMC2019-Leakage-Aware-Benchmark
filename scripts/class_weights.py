"""Class weights for each training split (Supplementary Table S3 of the revised manuscript).
Usage: python3 scripts/class_weights.py outputs/03_Data <out.csv>
Deep models (leap/src/leap/train.py): BCEWithLogitsLoss(pos_weight = n_normal / n_ALL) on the inner-training cells; Normal weight 1.0.
LightGBM and RBF-SVM (leap/src/leap/classical.py): class_weight="balanced", i.e. w_c = n / (2 * n_c) on the inner-training cells.
Splits are fixed (split seed 42), so the weights are the same for all seeds. Computed from saved files only."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.utils.class_weight import compute_class_weight
d = sys.argv[1]
m = pd.read_csv(os.path.join(d, "manifest.csv")).sort_values("idx"); y = m.label.values
assert (m.idx.values == np.arange(len(m))).all()
sp = json.load(open(os.path.join(d, "splits.json"))); rows = []
for arm in ["S", "R"]:
    for f in sp[arm]:
        it = np.array(f["inner_train"]); yt = y[it]; nA = int((yt == 1).sum()); nN = int((yt == 0).sum()); n = nA + nN
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=yt)
        assert abs(cw[0] - n / (2 * nN)) < 1e-12 and abs(cw[1] - n / (2 * nA)) < 1e-12
        rows.append(dict(arm=arm, fold=f["fold"], n_cells=n, n_ALL=nA, n_normal=nN, subjects=int(m.iloc[it].subject.nunique()),
                         pos_weight=nN / nA, bal_normal=cw[0], bal_ALL=cw[1]))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
