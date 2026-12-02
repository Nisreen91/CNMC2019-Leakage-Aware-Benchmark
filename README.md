# LEAP: Leakage Evaluation Across the Pipeline (C-NMC 2019)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24736249.svg)](https://doi.org/10.5281/zenodo.24736249)

Code, run registry, saved predictions, and analysis outputs for the manuscript

**LEAP: A Subject-Aware Framework for Quantifying Leakage in Leukemia Cell Classification**
Nisreen Albzour, Binghamton University (ORCID [0009-0000-9317-340X](https://orcid.org/0009-0000-9317-340X)).
Major revision for *Scientific Reports*, December 2026. Release `v2.0.2`, archived on Zenodo: https://doi.org/10.5281/zenodo.24736249 (all versions: https://doi.org/10.5281/zenodo.24730740)

The code of the original submission (preprint [arXiv:2606.24944](https://arxiv.org/abs/2606.24944)) is kept unchanged in
`cnmc2019_leakageaware_benchmark_multiseed.py`, and its README is in `legacy/README_original_submission.md`.

## 1. What LEAP does

LEAP measures how the unit of data splitting changes performance estimates for single-cell acute lymphoblastic
leukemia (ALL) classification on C-NMC 2019. Every model is trained twice with identical settings:

* **Arm S (subject-disjoint):** the three official C-NMC 2019 training folds, used leave-one-fold-out.
* **Arm R (random image-level):** a class-stratified random 3-fold split of the pooled 10,661 development cells, so cells
  of one subject can appear in training and test folds.

Both arms are evaluated on the labeled preliminary-phase set (1,867 cells, 28 subjects), used as an independent
subject-disjoint hold-out set. It is external to the training folds but internal to the C-NMC 2019 acquisition pipeline.
Per model and seed, LEAP reports:

* **Inflation** = internal CV AUROC (arm R) minus internal CV AUROC (arm S).
* **Optimism gap** = internal CV AUROC minus hold-out AUROC, within one arm.
* **Hold-out effect** = hold-out AUROC (arm R) minus hold-out AUROC (arm S), with a paired two-level bootstrap interval.

## 2. Repository layout

| Path | Content |
|---|---|
| `leap/src/leap/` | LEAP library used for all runs (identical to the run archive `leap_code.zip` v3; see section 7). |
| `leap/notebooks/` | Colab notebooks used for the runs: `LEAP_Runner.ipynb` (GPU), `LEAP_Classical.ipynb`, `LEAP_Analysis.ipynb`. |
| `leap/tests/` | Synthetic smoke test (fake archive, random weights, CPU). |
| `leap/LEAP_Framework_Specification.md`, `leap/README_code.md` | Pre-specified protocol and implementation notes. |
| `leap/CODE_ARCHIVE_MANIFEST.json` | SHA-256 of the run archive and of every file in it. |
| `scripts/` | Analysis, classical fitting, complexity, figures, verification (section 5). |
| `outputs/08_Logs/registry/` | 459 run records (363 GPU runs, 96 classical fits): settings, best epoch, run time, device. |
| `outputs/08_Logs/curves/` | Per-epoch training loss, inner-validation log-loss and AUROC for the 363 GPU runs. |
| `outputs/08_Logs/environment/` | Environment record of the classical fits. |
| `outputs/06_Predictions/` | Saved logits per run: inner validation, outer held-out fold, and hold-out set (`.npz`). |
| `outputs/03_Data/` | `manifest.csv` (cell index, file name, subject, label, partition, official fold) and `splits.json`. No images. |
| `results/analysis/` | All tables of the manuscript as CSV (per run, mean ± SD over seeds, leakage, bootstrap tests, Platt parameters). |
| `results/analysis_addendum/` | Post-hoc Holm adjustment of the 11 hold-out-effect p-values, and the class weights of each training split (Supplementary Table S3); both computed from saved files only. |
| `results/preliminary/` | Integrity check and preliminary metrics of the 363 GPU runs. |
| `results/complexity/` | Parameters, FLOPs, CPU inference time. |
| `results/figures/` | Figures 1 to 4 and Supplementary Figs. S1 and S2 (600 dpi). |
| `environment/` | Dependency files. |

Model checkpoints are not included because of their size. All reported results are computed from the saved
logits in `outputs/06_Predictions/`, so checkpoints are not needed to reproduce them.

## 3. Data

C-NMC 2019 (ALL Challenge dataset of ISBI 2019), The Cancer Imaging Archive, https://doi.org/10.7937/tcia.2019.dc64i46r,
licensed CC BY 3.0. The images are **not** redistributed here. Download the archive from TCIA and place it at
`<LEAP_WS>/03_Data/C-NMC_Leukemia.zip`. The code checks its SHA-256
(`8f7b7ac42a6d4861a761121e3c78f32c8c93f53d69fabd74c92b3b708161bccd`). The files in `outputs/03_Data/` contain only the
public file names, the dataset's subject codes, labels, and partitions.

| Partition | Cells (ALL / normal) | Subjects (ALL / normal) |
|---|---|---|
| Development folds 0, 1, 2 | 10,661 (7,272 / 3,389) | 73 (47 / 26) |
| Preliminary-phase hold-out set | 1,867 (1,219 / 648) | 28 (13 / 15) |

The final-phase test set is not used because its labels are not public.

## 4. Protocol (fixed in `leap/src/leap/config.py`)

* **Splits:** fixed partitions (split seed 42). Inner 80/20 split of each outer training partition for tuning and early
  stopping: by subject (class-stratified) in arm S, by cell in arm R. The hold-out set is never used for training, tuning,
  early stopping, calibration, or threshold selection.
* **Models:** LightGBM and RBF-SVM on frozen 1,280-d EfficientNet-B0 features (`efficientnet_b0.ra_in1k`); fine-tuned
  EfficientNet-B0, EfficientNet-B1, ConvNeXt-Tiny, ViT-Tiny, Swin-Tiny (timm 1.0.31, ImageNet weights). Input 224 × 224,
  batch 32, flips, rotation ±15°, color jitter 0.05.
* **Tuning budget:** four settings per architecture, per outer fold, at seed 42; selection by inner-validation AUROC
  (ties by log-loss).
  CNNs: lr {1e-4, 3e-4} × weight decay {1e-4, 0.05}, constant lr, ≤ 15 epochs, patience 4.
  Transformers: lr {5e-5, 1e-4} × layer-wise decay {1.0, 0.75}, weight decay 0.05, 1-epoch warm-up + cosine, ≤ 20 epochs, patience 5.
  LightGBM: num_leaves {15, 31} × learning rate {0.03, 0.05}, 400 trees. RBF-SVM: C {0.5, 1, 2, 4}, gamma = scale.
* **Seeds:** 42, 123, 2024, 7, 77 (seed 42 = tuning run; the selected setting is retrained with the other four).
* **Class imbalance:** loss weighting only (deep: BCE positive-class weight n_normal/n_ALL; classical: balanced weights).
* **Calibration:** Platt scaling per fold model, fitted on its own outer held-out fold. Hold-out probability = mean of the
  three calibrated fold-model probabilities. Calibrated CV metrics are therefore apparent estimates.
* **Threshold:** Youden index of the pooled out-of-fold calibrated development predictions (per model, arm, seed),
  applied unchanged to the hold-out set.
* **Subject level:** mean cell probability per subject, same threshold.
* **Statistics:** mean ± SD over seeds; paired, class-stratified two-level bootstrap (2,000 resamples of hold-out subjects
  within class and of seeds); Holm correction over 18 pre-specified tests (each model vs EfficientNet-B0, arm S;
  AUROC, balanced accuracy, Brier score).
* **Additional conditions:** stain ablation (Macenko normalization; HED augmentation ±5%) for EfficientNet-B0 and ViT-Tiny
  with the settings selected without stain handling; ViT-Tiny reference with the original shared configuration (one seed).

## 5. Installation and reproduction

```bash
git clone https://github.com/Nisreen91/CNMC2019-Leakage-Aware-Benchmark
cd CNMC2019-Leakage-Aware-Benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements-analysis.txt
python scripts/verify_code.py                      # library = run archive v3
```

**A. Reproduce all reported numbers and figures from the saved predictions (CPU, no images needed):**

```bash
LEAP_WS=outputs python scripts/full_analysis.py my_results          # tables (2,000 bootstrap resamples)
python scripts/holdout_effect_holm.py my_results/holdout_effect_bootstrap.csv my_results/holdout_effect_holm11.csv
python scripts/class_weights.py outputs/03_Data my_results/class_weights_by_training_split.csv
LEAP_WS=outputs python scripts/make_figs.py outputs my_results my_figures
python scripts/make_figure1.py <path>/C-NMC_Leukemia.zip outputs/03_Data/manifest.csv my_figures   # Figure 1 (needs the dataset archive for the cell images)
LEAP_WS=outputs PRELIM_LOCAL_COPY=1 python scripts/prelim_eval.py   # integrity check and preliminary metrics
```

Compare `my_results/` with `results/analysis/`.

**B. Re-run the experiments (GPU; requires the dataset):** open `leap/notebooks/LEAP_Runner.ipynb` in Colab, set the
workspace path `WS`, copy `leap/src` as `02_Source_Code/leap_code.zip` into it (or edit the notebook to import
`leap/src`), and run the blocks in the order given in `leap/README_code.md` (E0a, E0b, E1, E2, E3, VITREF).
The classical models: `LEAP_WS=<workspace> python scripts/run_classical.py` (CPU).
Complexity: `NT=1 REPS=<n> python scripts/run_complexity.py complexity.json`.
Bit-exact GPU reproducibility is not guaranteed.

## 6. Environment used for the reported results

* GPU runs (363): Google Colab, NVIDIA Tesla T4, PyTorch 2.14.1 (CUDA 13.0), timm 1.0.31 (recorded per run in the registry).
* Classical fits (96) and all analyses: CPU (2 vCPU), Python 3.13, PyTorch 2.15.0, timm 1.0.31, scikit-learn 1.9.1,
  LightGBM 4.7.0 (`outputs/08_Logs/environment/`). The classical fits ran outside Colab because no Colab runtime was
  available at that time; code, data hash, and backbone weights (SHA-256 recorded) were the same.
* CPU inference times in `results/complexity/` come from a single measurement on a shared cloud virtual machine and
  indicate relative cost only.

## 7. Correspondence with the code used for the results, and portability changes

All 459 runs used `leap_code.zip` v3 (SHA-256 `924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95`,
recorded in every analysis log). `leap/src`, `leap/tests`, `leap/requirements.txt`, and `leap/README_code.md` are
byte-identical to the files in that archive (`python scripts/verify_code.py`). Changes made after the experiments, for
publication only, are listed in [CHANGES_PORTABILITY.md](CHANGES_PORTABILITY.md). None changes a computation.

## 8. Citation and license

Code: MIT License (see `LICENSE`). Derived outputs (predictions, tables) refer to C-NMC 2019 images, which remain under
their CC BY 3.0 license; please cite the dataset. Citation metadata: [CITATION.cff](CITATION.cff). Archived release: https://doi.org/10.5281/zenodo.24736249
