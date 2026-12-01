"""One call to prepare everything a notebook needs: verified data, manifest, splits, caches."""
import json, os
import numpy as np
from . import config as C, data as D, splits as S


def prepare(variants=("raw",), check_hash=True, zip_path=None):
    raw = D.verify_and_extract(zip_path or C.ZIP_PATH, check_hash=check_hash)
    rows = D.build_manifest(raw)
    summary = D.check_manifest(rows)
    D.save_or_check_manifest(rows)
    sp = S.make_splits(rows)
    rep = S.check_splits(sp, rows)
    S.save_or_load(sp)
    os.makedirs(C.path("08_Logs"), exist_ok=True)
    json.dump(dict(manifest=summary, splits=rep), open(C.path("08_Logs", "data_checks.json"), "w"), indent=1)
    labels = np.array([r["label"] for r in rows]); subjects = np.array([r["subject"] for r in rows])
    caches = {"raw": D.build_cache(rows, "raw")}
    if "macenko" in variants:
        refp = C.path("03_Data", "macenko_reference.json")
        if os.path.exists(refp):
            ref = json.load(open(refp))
        else:
            ref = D.macenko_reference(rows); json.dump(ref, open(refp, "w"))
        caches["macenko"] = D.build_cache(rows, "macenko", ref)
    return dict(rows=rows, labels=labels, subjects=subjects, splits=sp, caches=caches, summary=summary, split_report=rep)
