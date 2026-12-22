"""Composition of the training, validation, and test partitions of both arms, and hyperparameter selection and early
stopping per model and arm (Supplementary Tables S13 and S14). Descriptive; computed from the fixed splits, the manifest,
the run registry, and the selected settings. No model is trained.
Usage: python3 scripts/partition_composition.py <repository_root> <out_dir>"""
import json, csv, sys, os, glob, statistics as st, collections
root, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
man = {int(r['idx']): r for r in csv.DictReader(open(f'{root}/outputs/03_Data/manifest.csv'))}
spl = json.load(open(f'{root}/outputs/03_Data/splits.json'))
# ---- Supplementary Table S13: composition per arm, fold, partition
rows = []
for arm in 'SR':
    for f in spl[arm]:
        parts = {'outer_train': f['inner_train'] + f['inner_val'], 'inner_train': f['inner_train'],
                 'inner_val': f['inner_val'], 'outer_test': f['outer_test']}
        subj = {k: {man[i]['subject'] for i in v} for k, v in parts.items()}
        for k, ix in parts.items():
            c = collections.Counter(man[i]['subject'] for i in ix)
            lab = {man[i]['subject']: man[i]['label'] for i in ix}
            nall = sum(man[i]['label'] == '1' for i in ix)
            ov = {'inner_train': '', 'outer_train': '',
                  'inner_val': len(subj['inner_val'] & subj['inner_train']),
                  'outer_test': len(subj['outer_test'] & subj['outer_train'])}[k]
            rows.append(dict(arm=arm, fold=f['fold'], partition=k, cells=len(ix), cells_ALL=nall,
                             prop_ALL=round(nall / len(ix), 3), subjects=len(c),
                             subjects_ALL=sum(v == '1' for v in lab.values()),
                             subjects_normal=sum(v == '0' for v in lab.values()),
                             median_cells_per_subject=st.median(c.values()),
                             subjects_shared_with_training=ov))
with open(f'{out}/partition_composition.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---- Supplementary Table S14: early stopping and selection (main runs: seed 42 = selected tuning run, seeds 123, 2024, 7, 77)
sel = {(r['model'], r['arm'], int(r['fold'])): int(r['selected_hp_idx'])
       for r in csv.DictReader(open(f'{root}/results/analysis/selected_hyperparameters.csv'))}
reg = {}
for p in glob.glob(f'{root}/outputs/08_Logs/registry/*.json'):
    d = json.load(open(p)); reg[d['run_id']] = d
runs = collections.defaultdict(list)
for d in reg.values():
    s = d['spec']
    if s.get('stain') != 'none' or s['exp'] not in ('E0a', 'E0b', 'E1', 'E2'): continue
    if s['exp'] in ('E0a', 'E0b') and s['hp_idx'] != sel[(s['model'], s['arm'], s['fold'])]: continue
    if s['exp'] in ('E1', 'E2'): assert s['hp_idx'] == sel[(s['model'], s['arm'], s['fold'])], d['run_id']
    runs[(s['model'], s['arm'])].append(d)
def ms(v): return f"{st.mean(v):.1f} ± {st.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"
def ms3(v): return f"{st.mean(v):.3f} ± {st.stdev(v):.3f}"
# transformers: layer-wise decay was not applied by the scheduler (leap/README_code.md, item 11), so settings 0 and 1 are
# the same effective configuration, as are settings 2 and 3
def eff(mdl, hp): return hp // 2 if mdl in ('ViT-Tiny', 'Swin-Tiny') else hp
rows2 = []
models = ['LightGBM', 'RBF-SVM', 'EfficientNet-B0', 'EfficientNet-B1', 'ConvNeXt-Tiny', 'ViT-Tiny', 'Swin-Tiny']
for mdl in models:
    for arm in 'SR':
        R = runs[(mdl, arm)]
        seeds = sorted({d['spec']['seed'] for d in R}); folds = sorted({d['spec']['fold'] for d in R})
        hps = [sel[(mdl, arm, k)] for k in range(3)]
        deep = 'best_epoch' in R[0]
        row = dict(model=mdl, arm=arm, n_runs=len(R), seeds=' '.join(map(str, seeds)), folds=len(folds),
                   selected_setting_fold0_1_2='/'.join(map(str, hps)),
                   folds_with_setting_different_from_other_arm=sum(sel[(mdl, 'S', k)] != sel[(mdl, 'R', k)] for k in range(3)),
                   folds_with_effective_configuration_different=sum(
                       eff(mdl, sel[(mdl, 'S', k)]) != eff(mdl, sel[(mdl, 'R', k)]) for k in range(3)),
                   inner_val_auroc=ms3([d['inner_val_auroc'] for d in R]))
        if deep:
            mx = R[0]['schedule']['max_epochs']
            row.update(max_epochs=mx, best_epoch=ms([d['best_epoch'] for d in R]),
                       epochs_run=ms([d['epochs_run'] for d in R]),
                       runs_reaching_max_epochs=f"{sum(d['epochs_run'] == mx for d in R)}/{len(R)}")
        else:
            row.update(max_epochs='n/a', best_epoch='n/a', epochs_run='n/a', runs_reaching_max_epochs='n/a')
        rows2.append(row)
with open(f'{out}/stopping_and_selection.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows2[0])); w.writeheader(); w.writerows(rows2)
for r in rows: print(r)
for r in rows2: print(r)
