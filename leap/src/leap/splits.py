"""Outer/inner splits for the two LEAP arms.

Arm S (subject-aware): outer = official subject-disjoint folds (leave-one-fold-out);
inner = class-stratified 80/20 split of the outer-training SUBJECTS.
Arm R (random image-level): outer = StratifiedKFold(3, shuffle, seed) on pooled cells;
inner = stratified 80/20 split of the outer-training CELLS.
The preliminary hold-out set is never used for training, tuning, early stopping, calibration or thresholds.
"""
import json, os
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from . import config as C


def _subject_split(subjects, labels, frac, seed):
    """Class-stratified subject split: each subject is single-class, so stratify over subjects."""
    subj = np.unique(subjects)
    lab = np.array([labels[subjects == s][0] for s in subj])
    tr, va = train_test_split(subj, test_size=frac, stratify=lab, random_state=seed)
    return set(tr.tolist()), set(va.tolist())


def make_splits(rows, seed=C.SPLIT_SEED):
    dev = [r for r in rows if r["split"] == "dev"]
    idx = np.array([r["idx"] for r in dev])
    y = np.array([r["label"] for r in dev])
    subj = np.array([r["subject"] for r in dev])
    fold = np.array([r["fold"] for r in dev])
    out = {"S": [], "R": []}
    for k in range(C.N_FOLDS):
        trm = fold != k
        tr_s, va_s = _subject_split(subj[trm], y[trm], C.INNER_VAL_FRAC, seed + k)
        inner_tr = idx[trm & np.isin(subj, list(tr_s))]
        inner_va = idx[trm & np.isin(subj, list(va_s))]
        out["S"].append(dict(fold=k, inner_train=inner_tr.tolist(), inner_val=inner_va.tolist(), outer_test=idx[~trm].tolist()))
    skf = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(idx, y)):
        itr, iva = train_test_split(tr, test_size=C.INNER_VAL_FRAC, stratify=y[tr], random_state=seed + k)
        out["R"].append(dict(fold=k, inner_train=idx[itr].tolist(), inner_val=idx[iva].tolist(), outer_test=idx[te].tolist()))
    out["holdout"] = [r["idx"] for r in rows if r["split"] == "holdout"]
    return out


def check_splits(sp, rows):
    subj = {r["idx"]: r["subject"] for r in rows}
    ho = set(sp["holdout"])
    rep = {}
    for arm in C.ARMS:
        tests = []
        for f in sp[arm]:
            a, b, c = map(set, (f["inner_train"], f["inner_val"], f["outer_test"]))
            assert not (a & b or a & c or b & c or (a | b | c) & ho), (arm, f["fold"])
            sa, sb, sc = ({subj[i] for i in s} for s in (a, b, c))
            rep[f"{arm}{f['fold']}"] = dict(n_train=len(a), n_val=len(b), n_test=len(c),
                                             subj_overlap_train_val=len(sa & sb), subj_overlap_train_test=len(sa & sc))
            if arm == "S":
                assert not (sa & sb or sa & sc or sb & sc), f
            tests.append(c)
        assert set().union(*tests) == {r["idx"] for r in rows if r["split"] == "dev"}
    return rep


def save_or_load(sp, out=None):
    """Splits are written once; later sessions must regenerate identical splits."""
    out = out or C.path("03_Data", "splits.json")
    if os.path.exists(out):
        old = json.load(open(out))
        if old != json.loads(json.dumps(sp)):
            raise RuntimeError("Regenerated splits differ from stored splits")
    else:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(sp, open(out, "w"))
    return out
