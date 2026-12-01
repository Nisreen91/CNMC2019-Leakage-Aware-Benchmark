---
title: "LEAP: Leakage Evaluation Across the Pipeline — Final Revision Specification"
subtitle: "Scientific Reports major revision, submission 94d4aa62-7aa3-4d2a-84d2-b56f62f2a30b"
date: "Approved November 26, 2026"
---

# 1. Identity

**Framework:** LEAP (Leakage Evaluation Across the Pipeline).

**Revised title:** LEAP: A Subject-Aware Framework for Quantifying Leakage in Leukemia Cell Classification.

**Scope rule (approved):** implement only what the editor and reviewers require, with the simplest scientifically valid procedure for each requirement. No optional experiments or analyses.

**Contribution (to be confirmed by results):** LEAP quantifies how much image-level (patient-leaky) evaluation inflates internal performance estimates for frozen-feature, convolutional, and transformer models on C-NMC 2019, and how far those internal estimates are from performance on an independent subject-disjoint hold-out set, with training-seed and patient-level uncertainty reported together.

# 2. Data

| Item | Specification |
|---|---|
| Source | C-NMC 2019 (TCIA), `03_Data/C-NMC_Leukemia.zip`, SHA-256 `8f7b7ac4…161bccd` (verified before every run) |
| Development set | Official training folds fold_0, fold_1, fold_2: 10,661 cells, 73 subjects (47 ALL, 26 Normal) |
| Hold-out set | Preliminary-phase set: 1,867 cells, 28 subjects (13 ALL, 15 Normal); used only for final evaluation |
| Excluded | Final-phase set (labels not public) |
| Terminology | "Independent subject-disjoint hold-out set": external to the training folds, internal to the C-NMC 2019 acquisition pipeline |
| Preprocessing | Decode once, resize to 224 × 224 (deterministic), cache as uint8 arrays on the Colab local disk; ImageNet normalization; augmentation per epoch: horizontal and vertical flips, rotation ±15°, colour jitter 0.05 |

# 3. Models (7) and seeds (5)

| Family | Models | Notes |
|---|---|---|
| Frozen-feature classical | LightGBM, RBF-SVM | On frozen ImageNet EfficientNet-B0 features (cached once). SVM without internal Platt scaling (decision function). LightGBM with bagging enabled. |
| CNN | EfficientNet-B0, EfficientNet-B1, ConvNeXt-Tiny | ImageNet-pretrained (timm) |
| Vision transformer | ViT-Tiny, Swin-Tiny | ImageNet-pretrained (timm) |

Seeds: **42, 123, 2024, 7, 77**, reset identically before every model, fold, arm, and block. RBF-SVM is deterministic and is reported with SD = 0 (verified).

# 4. Evaluation arms (leakage protocol)

| Arm | Outer partition (3 folds) | Inner split (tuning and early stopping) |
|---|---|---|
| **S** subject-disjoint | Official folds, leave-one-fold-out | 80/20 split of the outer-training subjects, class-stratified by subject |
| **R** random image-level | StratifiedKFold(3, shuffle, seed 42) on the pooled 10,661 cells | 80/20 stratified split of the outer-training cells |

The outer held-out fold is never used for training, tuning, or early stopping. Each arm is tuned only within its own partitions (no information flow between arms). Both arms' models are evaluated on the hold-out set.

# 5. Training and tuning

* **Nested tuning, equal budget:** 4 settings per architecture, per outer fold, seed 42; selection by inner-validation AUROC (tie-break: log-loss).
  * CNNs: learning rate {1e-4, 3e-4} × weight decay {1e-4, 5e-2}; constant learning rate; max 15 epochs, patience 4.
  * Transformers: learning rate {5e-5, 1e-4} × layer-wise decay {1.0, 0.75}; 1-epoch warm-up, cosine schedule; max 20 epochs, patience 5.
  * LightGBM: num_leaves {15, 31} × learning rate {0.03, 0.05}; RBF-SVM: C {0.5, 1, 2, 4}.
* **Common:** AdamW, batch 32, mixed precision, BCE loss with positive weight n_Normal / n_ALL of the training split (classical: class_weight = "balanced").
* **Reuse:** the selected seed-42 tuning run of each fold is the seed-42 main run.
* **ViT-Tiny reference:** original configuration (lr 3e-4, wd 1e-4, constant, 8 epochs, patience 3) once per outer fold of arm S, seed 42; excluded from selection (answers R3.2).

# 6. Prediction, calibration, threshold (post-hoc, no retraining)

* **Calibration:** Platt scaling (two-parameter logistic on the model logit), fitted for each fold model on that model's own outer held-out fold, applied to that model's hold-out logits. One method for all seven models.
* **Hold-out prediction:** mean of the three fold models' calibrated probabilities (all models, classical included).
* **Threshold:** Youden index on the pooled out-of-fold calibrated development predictions of the same arm, model, and seed; applied unchanged to the hold-out set.
* **Patient level:** mean calibrated cell probability per subject; AUROC and balanced accuracy over the 28 hold-out subjects.

# 7. Metrics

AUROC, AUPRC, balanced accuracy, sensitivity, specificity, F1 (ALL), macro-F1, Brier score, ECE (15 equal-width bins; same bins for reliability diagrams), before and after calibration. Baselines: majority class (predict ALL) and constant development prevalence. Complexity: parameters, FLOPs at 224 × 224, inference time per image on the logged GPU.

# 8. Leakage quantities (core LEAP outputs)

* **Inflation** = internal CV AUROC (arm R) − internal CV AUROC (arm S), per model and seed.
* **Optimism gap** = internal CV AUROC − hold-out AUROC, per arm, model, and seed.
* **Hold-out effect** = hold-out AUROC (arm R models) − hold-out AUROC (arm S models).

# 9. Stain ablation (R2.14)

EfficientNet-B0 and ViT-Tiny × {Macenko normalization (cached), HED stain augmentation} × {arm S, arm R} × 5 seeds × 3 folds. The "none" condition reuses the main runs. Settings reused from the same arm and fold (fixed-hyperparameter ablation). Reported: hold-out AUROC, inflation, optimism gap.

# 10. Statistics

* Primary: paired, class-stratified, two-level bootstrap (2,000 resamples): resample the 13 ALL and 15 Normal hold-out subjects and the 5 seeds with replacement; 95% percentile intervals for differences. Pre-specified comparisons: each model vs. EfficientNet-B0 on hold-out AUROC, balanced accuracy, and Brier score (Holm-adjusted); inflation and optimism gap per model.
* Image-level DeLong and McNemar tests: removed.

# 11. Runs

| Block | Runs |
|---|---|
| E0a tuning, arm S (5 deep × 4 settings × 3 folds) | 60 |
| E0b tuning, arm R | 60 |
| E1 main, arm S (seeds 123, 2024, 7, 77) | 60 |
| E2 main, arm R (seeds 123, 2024, 7, 77) | 60 |
| E3 stain ablation | 120 |
| ViT-Tiny reference | 3 |
| **Total GPU runs** | **363** |

Classical models (CPU): about 140 fits. Everything else uses saved predictions.

# 12. Outputs and resumption (Google Drive)

`Scientific_Reports_Revision_2026/`: 05_Checkpoints (best weights per run), 06_Predictions (logits for inner validation, outer held-out fold, and hold-out set per run; calibration parameters), 04_Results (tables), 07_Figures (≥ 300 dpi, colour-blind-safe, no in-plot titles), 08_Logs (run registry, per-epoch curves, configs, environment and GPU). A run whose registry entry is complete is skipped; interrupted runs restart that fold from scratch.

# 13. Removed from the original study

Image-level DeLong and McNemar tests, temperature scaling on SVM Platt outputs, Grad-CAM section and morphology claim, the "conservative lower bound" and "realistic difficulty" claims, "external", "genuinely", "honest(ly)", "reliable".
