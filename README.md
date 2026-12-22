# LEAP: Leakage Evaluation Across the Pipeline (C-NMC 2019)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24730740.svg)](https://doi.org/10.5281/zenodo.24730740)

Code, run registry, saved predictions, analysis outputs, and figure scripts for the study

**LEAP Evaluation Framework for Quantifying Subject Level Data Leakage in Acute Lymphoblastic Leukemia Cell Classification**
Nisreen Albzour, School of Systems Science and Industrial Engineering, Binghamton University
(ORCID [0009-0000-9317-340X](https://orcid.org/0009-0000-9317-340X)).

Release `v2.2.0`. All versions of this repository are archived on Zenodo: https://doi.org/10.5281/zenodo.24730740
(this DOI resolves to the latest version; each version also has its own DOI, listed on the Zenodo record).

## 1. What LEAP does

LEAP is an evaluation framework for single-cell acute lymphoblastic leukemia (ALL) classification on C-NMC 2019. It
does not introduce a new learning algorithm. It measures how the unit of data splitting changes performance estimates,
and how far internal estimates lie from performance on unseen subjects. Every model is trained under two arms with the
same tuning budget, calibration, and threshold rule:

* **Arm S (subject-disjoint):** the three official C-NMC 2019 training folds, used leave-one-fold-out.
* **Arm R (random image-level):** a class-stratified random 3-fold split of the pooled 10,661 development cells, so cells
  of one subject can appear in both training and test folds.

Both arms are evaluated on the labeled preliminary-phase set (1,867 cells, 28 subjects), used as an independent
subject-disjoint hold-out set. It is external to the training folds but internal to the C-NMC 2019 acquisition pipeline,
so it provides subject-independent validation, not external institutional validation. Per model and training seed,
LEAP reports three contrasts:

* **Inflation** = internal CV AUROC (arm R) − internal CV AUROC (arm S).
* **Optimism gap** = internal CV AUROC − hold-out AUROC, within one arm.
* **Hold-out effect** = hold-out AUROC (arm R) − hold-out AUROC (arm S). This is a contrast between two complete training
  protocols, which also differ in training-subject diversity and inner-validation composition; it is not an isolated
  effect of leakage.

Calibration (Platt scaling) and the decision threshold (Youden index) are fitted on development data only, and their
transfer to the unseen hold-out subjects is assessed.

## 2. Repository structure

| Path | Content |
|---|---|
| `leap/src/leap/` | LEAP library (code archive v3; see `docs/CODE_PROVENANCE.md`). |
| `leap/notebooks/LEAP_Runner.ipynb` | Notebook used for the 363 GPU runs (Google Colab). |
| `leap/tests/` | Synthetic smoke test (fake archive, random weights, CPU). |
| `leap/LEAP_Framework_Specification.md` | Analysis specification, fixed before the experiments. |
| `leap/README_code.md`, `leap/requirements.txt` | Implementation notes and library requirements. |
| `leap/CODE_ARCHIVE_MANIFEST.json` | SHA-256 of code archive v3 and of every file in it. |
| `scripts/` | Analysis, figure, verification, and run scripts (section 5). |
| `outputs/03_Data/` | `manifest.csv` (cell index, file name, subject code, label, partition, official fold) and `splits.json`. No images. |
| `outputs/06_Predictions/` | Saved logits of every run on the inner-validation cells, the outer held-out fold, and the hold-out set (459 `.npz` files). |
| `outputs/08_Logs/registry/` | 459 run records (363 GPU runs, 96 classical fits): settings, best epoch, run time, device. |
| `outputs/08_Logs/curves/` | Per-epoch training loss, inner-validation log-loss, and inner-validation AUROC of the 363 GPU runs. |
| `outputs/08_Logs/environment/` | Environment record of the classical fits. |
| `results/analysis/` | All tables of the study as CSV (see the map in section 6). |
| `results/complexity/` | Parameters, FLOPs, and CPU inference time (`complexity_cpu.json`). |
| `results/integrity_and_metrics/` | Integrity check of all runs (`run_info.json`) and per-seed metrics at cell and subject level for development (out-of-fold) and hold-out predictions, calibrated and uncalibrated, including the secondary metrics accuracy and AURC. |
| `results/figures/` | Figures 1 to 5 and Supplementary Figures S1 to S3 (600 dpi; Figure 1 also as PDF and SVG). |
| `environment/` | Dependency files for training and for analysis. |
| `docs/CODE_PROVENANCE.md` | Correspondence between this repository and the code archives used for the runs. |

Model checkpoints are not included because of their size. All reported results are computed from the saved logits in
`outputs/06_Predictions/`, so checkpoints are not needed to reproduce them.

## 3. Data

C-NMC 2019 (ALL Challenge dataset of ISBI 2019), The Cancer Imaging Archive, https://doi.org/10.7937/tcia.2019.dc64i46r,
licensed CC BY 3.0. The images are **not** redistributed here. To re-run training, download the archive from TCIA and
place it at `<LEAP_WS>/03_Data/C-NMC_Leukemia.zip`; the code checks its SHA-256
(`8f7b7ac42a6d4861a761121e3c78f32c8c93f53d69fabd74c92b3b708161bccd`). The files in `outputs/03_Data/` contain only the
public file names, the dataset's subject codes, labels, and partitions.

| Partition | Cells (ALL / normal) | Subjects (ALL / normal) |
|---|---|---|
| Development folds 0, 1, 2 | 10,661 (7,272 / 3,389) | 73 (47 / 26) |
| Preliminary-phase hold-out set | 1,867 (1,219 / 648) | 28 (13 / 15) |

The final-phase test set is not used because its labels are not public.

## 4. Protocol (fixed in `leap/src/leap/config.py`)

* **Splits:** fixed partitions (split seed 42). Inner 80/20 split of each outer training partition for tuning and early
  stopping: by subject (class-stratified) in arm S, by cell (class-stratified) in arm R. The hold-out set is never used for
  training, tuning, early stopping, calibration, or threshold selection.
* **Models:** LightGBM and RBF-SVM on frozen 1,280-dimensional EfficientNet-B0 features (`efficientnet_b0.ra_in1k`);
  fine-tuned EfficientNet-B0, EfficientNet-B1, ConvNeXt-Tiny, ViT-Tiny, and Swin-Tiny (timm 1.0.31, ImageNet weights).
  Input 224 × 224, batch 32, horizontal and vertical flips, rotation ±15°, color jitter 0.05.
* **Tuning:** four runs per architecture and outer fold, at seed 42; selection by inner-validation AUROC (ties broken by
  log-loss). The four runs cover four distinct configurations, except for the transformers (two).
  CNNs: learning rate {1e-4, 3e-4} × weight decay {1e-4, 0.05}, constant learning rate, ≤ 15 epochs, patience 4.
  Transformers: learning rate {5e-5, 1e-4}, two runs each, weight decay 0.05, one-epoch warm-up and cosine schedule,
  ≤ 20 epochs, patience 5. Layer-wise decay {1.0, 0.75} was specified and is recorded in the registry, but the
  learning-rate scheduler did not apply it, so settings 0 and 1 are the same effective configuration, as are settings
  2 and 3 (see `leap/README_code.md`, item 11). LightGBM: num_leaves {15, 31} × learning rate {0.03, 0.05}, 400 trees.
  RBF-SVM: C {0.5, 1, 2, 4}, gamma = scale.
* **Seeds:** 42, 123, 2024, 7, 77. Seed 42 is the tuning run; the selected setting is trained with the other four seeds.
* **Class imbalance:** loss weighting only (deep models: positive-class weight n_normal / n_ALL; classical models:
  balanced class weights).
* **Calibration:** Platt scaling per fold model, fitted on its own outer held-out fold. The hold-out probability is the
  mean of the three calibrated fold-model probabilities. Calibrated CV metrics are therefore apparent estimates.
* **Threshold:** Youden index of the pooled out-of-fold calibrated development predictions (per model, arm, and seed),
  applied unchanged to the hold-out set.
* **Subject level:** mean calibrated cell probability per subject, with the same threshold.
* **Statistics:** mean ± SD over seeds. Paired, class-stratified, two-level bootstrap (2,000 resamples of hold-out subjects
  within class and of seeds). Pre-specified comparisons: each model versus EfficientNet-B0 in arm S on hold-out AUROC,
  balanced accuracy, and Brier score, Holm-adjusted over these 18 tests. The 11 hold-out-effect tests are Holm-adjusted
  separately as a supplementary analysis that was not part of the pre-specified family.
* **Additional conditions:** stain ablation (Macenko normalization; HED augmentation ±5%) for EfficientNet-B0 and ViT-Tiny
  with the settings selected without stain handling; ViT-Tiny reference configuration (one seed).

## 5. Installation and reproduction

```bash
git clone https://github.com/Nisreen91/CNMC2019-Leakage-Aware-Benchmark
cd CNMC2019-Leakage-Aware-Benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements-analysis.txt
python scripts/verify_code.py          # checks the library against code archive v3
```

### A. Reproduce all reported numbers and figures from the saved predictions (CPU, no images needed)

Run from the repository root. The commands write to `my_results/` and `my_figures/`; compare them with
`results/analysis/` and `results/figures/`. On a 2-core CPU, the first command takes about 2 minutes and the subject-level
analysis about 1 minute.

```bash
LEAP_WS=outputs python scripts/full_analysis.py my_results                    # main tables, leakage quantities, bootstrap tests
python scripts/holdout_effect_holm.py my_results/holdout_effect_bootstrap.csv my_results/holdout_effect_bootstrap_holm11.csv
python scripts/class_weights.py outputs/03_Data my_results/class_weights_by_training_split.csv
python scripts/partition_composition.py . my_results                          # partition composition; selection and early stopping
python scripts/subject_level_analysis.py . my_results                         # subject-weighted metrics; development vs hold-out probabilities
python scripts/confusion_matrices.py . my_results                             # cell- and subject-level confusion matrices
python scripts/make_figure1.py my_figures                                     # Figure 1 (schematic; no data read)
python scripts/make_figure2_confusion.py my_results my_figures                # Figure 2
LEAP_WS=outputs python scripts/make_figs.py outputs my_results my_figures      # Figures 3 to 5, Supplementary Figures S1 to S3
```

`subject_level_analysis.py` and `confusion_matrices.py` read `results/analysis/per_run_metrics.csv` as a reference and
stop with an error if a reconstructed threshold or metric differs from it by more than 1e-9. `make_figs.py` reads the
outputs of `full_analysis.py` and `subject_level_analysis.py` from the folder given as its second argument, and
`make_figure2_confusion.py` reads the output of `confusion_matrices.py` from the folder given as its first argument.

Integrity check of all runs and per-seed metrics at cell and subject level (`results/integrity_and_metrics/`). The script
writes to `<LEAP_WS>/04_Results/`, so run it on a copy of `outputs/`:

```bash
cp -r outputs /tmp/ws && LEAP_WS=/tmp/ws CHECK_LOCAL_COPY=1 CHECK_TAG=check python scripts/integrity_and_metrics.py
```

### B. Re-run the experiments (GPU; requires the dataset)

Open `leap/notebooks/LEAP_Runner.ipynb` in Colab, set the workspace path `WS`, place the library in the workspace as
`02_Source_Code/leap_code.zip` (a zip of `leap/src`, or edit the notebook to import `leap/src`), and run the blocks in the
order given in `leap/README_code.md` (E0a, E0b, E1, E2, E3, VITREF). Classical models:
`LEAP_WS=<workspace> python scripts/run_classical.py` (CPU). Complexity: `NT=1 REPS=<n> python scripts/run_complexity.py complexity.json`.
GPU training is not guaranteed to be bit-exact across hardware and library versions.

## 6. Map from the study to the files

| Item | File(s) in `results/` |
|---|---|
| Table 1 (models, settings, complexity) | `analysis/selected_hyperparameters.csv`, `complexity/complexity_cpu.json` |
| Table 2 (hold-out performance, arm S) | `analysis/summary_mean_sd_over_seeds.csv`, `analysis/per_run_metrics.csv`, `analysis/baselines.json` |
| Table 3 (leakage quantities) | `analysis/leakage_summary.csv`, `analysis/leakage_per_seed.csv`, `analysis/holdout_effect_bootstrap.csv`, `analysis/holdout_effect_bootstrap_holm11.csv` |
| Figure 1 | `figures/Figure1_LEAP_framework.{pdf,svg,png}` |
| Figure 2 | `figures/Figure2_confusion.png`; data: `analysis/confusion_matrices_pooled.csv` |
| Figures 3, 4, 5 | `figures/Figure3_reliability.png`, `figures/Figure4_leakage.png`, `figures/Figure5_bootstrap.png` |
| Supplementary Table S1 | `analysis/subject_composition.csv` |
| Supplementary Tables S2, S3, S4 | `analysis/selected_hyperparameters.csv`, `analysis/class_weights_by_training_split.csv`, `complexity/complexity_cpu.json` |
| Supplementary Tables S5 to S10 | `analysis/summary_mean_sd_over_seeds.csv` (conditions `main`, `macenko`, `hed_aug`, `vitref`), `analysis/per_run_metrics.csv`, `analysis/platt_parameters.csv`; cross-validation metrics, uncalibrated metrics, accuracy, and AURC: `integrity_and_metrics/summary_mean_sd.csv` and `integrity_and_metrics/per_seed_metrics.csv` |
| Supplementary Table S12 | `analysis/prespecified_tests_armS_holm.csv` |
| Supplementary Tables S13, S14 | `analysis/partition_composition.csv`, `analysis/stopping_and_selection.csv` (folds differing in Table S14: column `folds_with_effective_configuration_different`) |
| Supplementary Table S15 | `analysis/subject_weighted_metrics_summary.csv`, `analysis/subject_weighted_metrics_per_seed.csv` |
| Supplementary Table S16 | `analysis/subject_probability_comparison_summary.csv`, `analysis/subject_probability_values_per_seed.csv` |
| Supplementary Table S17 | `analysis/confusion_matrices_pooled.csv`, `analysis/confusion_matrices_per_seed.csv` |
| Supplementary Figures S1, S2, S3 | `figures/FigureS1_curves.png`, `figures/FigureS2_subject_probabilities.png`, `figures/FigureS3_prediction_distributions.png` |

Table 4 and Supplementary Table S11 report values from published studies and have no file here.

## 7. Environment used for the reported results

* GPU runs (363): Google Colab, NVIDIA Tesla T4, PyTorch 2.14.1 (CUDA 13.0), timm 1.0.31 (recorded per run in the registry).
* Classical fits (96) and all analyses: CPU (2 vCPU), Python 3.13, PyTorch 2.15.0, timm 1.0.31, scikit-learn 1.9.1,
  LightGBM 4.7.0 (`outputs/08_Logs/environment/`). The code, data hash, and backbone weights (SHA-256 recorded) were the
  same as for the GPU runs.
* CPU inference times in `results/complexity/` come from a single measurement on a shared cloud virtual machine and
  indicate relative computational cost only.

## 8. Code provenance

Three versions of the code archive `leap_code.zip` were used: v1 for 56 GPU runs, v2 for 93, and v3 for the other 214 GPU
runs, all 96 classical fits, and all analyses. The code for the models, configuration, data, and splits is identical in all
three. The computational code in `leap/` is identical to v3 (`python scripts/verify_code.py`; SHA-256
`924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95`, recorded in every analysis log). Details: [docs/CODE_PROVENANCE.md](docs/CODE_PROVENANCE.md).

## 9. Citation and license

Code: MIT License (see `LICENSE`). Derived outputs (predictions, tables) refer to C-NMC 2019 images, which remain under
their CC BY 3.0 license; please cite the dataset. Citation metadata: [CITATION.cff](CITATION.cff).
