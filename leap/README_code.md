# LEAP library

LEAP: Leakage Evaluation Across the Pipeline. Implements the analysis specification in `LEAP_Framework_Specification.md`.

## Layout
- `src/leap/` Python package. For the GPU runs it is placed in the workspace as `02_Source_Code/leap_code.zip`; the runner notebook extracts it and logs its SHA-256.
  - `config.py` fixed design: models, seeds, grids, schedules, paths.
  - `data.py` SHA-256 check, extraction (training folds + preliminary hold-out; final-phase test set not used), manifest, 224x224 uint8 cache, Macenko, HED augmentation, dataset.
  - `splits.py` arm S and arm R outer/inner splits with leakage checks.
  - `models.py` timm models, AdamW, warm-up + cosine (layer-wise decay: see item 11).
  - `train.py` deep runs, registry, resume, logits and fp16 checkpoints, block enumeration.
  - `classical.py` frozen EfficientNet-B0 features, LightGBM, RBF-SVM.
  - `evaluate.py` Platt, Youden, cell and patient metrics, leakage quantities, two-level bootstrap, Holm.
  - `complexity.py` parameters, FLOPs, ms/image.
  - `pipeline.py` one-call preparation of data, caches, and splits.
- `notebooks/LEAP_Runner.ipynb` GPU runs (one block per session). The classical fits and the analysis are run with the scripts in `../scripts/`.
- `tests/` synthetic smoke test (`mkzip.py` builds a fake archive with the real folder layout; `run1.py` runs every block end to end on CPU with random weights).

## Run order
1. Runner `E0a`, then `E0b` (tuning, seed 42; selected run = seed-42 main run).
2. Runner `E1`, `E2` (seeds 123, 2024, 7, 77 with the selected setting per arm and fold).
3. Runner `E3` (stain ablation), `VITREF`, `COMPLEXITY`.
4. Classical models: `scripts/run_classical.py` (CPU; independent of steps 1 to 3).
5. Analysis: `scripts/full_analysis.py` and the other analysis scripts (CPU; saved logits only).

## Implementation decisions not stated explicitly in the specification
1. Early stopping and best-epoch selection use inner-validation AUROC (same criterion as tuning).
2. Transformer weight decay is 0.05 for all four transformer settings.
3. Internal CV AUROC = mean of the three per-fold AUROCs on the outer held-out folds (raw logits; AUROC is invariant to Platt).
4. Classical models are fitted on the inner-training split only, as the deep models are. LightGBM keeps the original settings (400 trees, subsample 0.8, colsample 0.8, balanced weights) and adds `subsample_freq=1`, so bagging is active. RBF-SVM: StandardScaler + SVC(gamma="scale", balanced), decision function, no internal Platt.
5. Uncalibrated probability = sigmoid of the logit. For RBF-SVM the decision function is not a probability, so its pre-calibration Brier and ECE are not reported.
6. Macenko reference = median stain matrix and 99th-percentile concentrations of 200 development images (seed 42). Background pixels (max channel <= 20) are excluded and left unchanged. Images where estimation fails keep the raw image; the count is logged.
7. Bootstrap p-value: two-sided percentile rule, 2 x min(P(d <= 0), P(d >= 0)). Thresholds stay fixed inside the bootstrap.
8. Completion check: a run counts as complete only if its registry entry exists and its outputs (predictions; checkpoint for deep models) exist with the byte sizes recorded at save time (older entries: files opened and checked). Otherwise the run is redone. Resumption is per run, not per epoch.
9. Numerics: the per-epoch inner-validation AUROC used for early stopping and tuning applies a float32 sigmoid to the logits; for |logit| > ~16.6 this saturates (NumPy may warn 'overflow encountered in exp'). Checked on 128 saved runs: all saved logits finite (max |z| 181.9; 1.45% beyond float32 saturation); AUROC recomputed from float64 logits differs from the logged value by at most 6.4e-5; tuning selection identical in all 30 complete groups. Every run uses the same criterion. Evaluation (evaluate.py) uses a float64 stable sigmoid (scipy.special.expit) on saved logits.
10. Determinism: seeded Python/NumPy/PyTorch, cuDNN deterministic, seeded loader generator. Bit-exact GPU reproducibility is not guaranteed.
11. Layer-wise decay (transformers): `models.optimizer` passes `layer_decay` to timm, which stores a per-layer `lr_scale` in the parameter groups. Only timm's own schedulers apply `lr_scale`; the `LambdaLR` scheduler used here does not. All layers were therefore trained with the same learning rate, also in the 66 runs whose registry entry has `layer_decay` 0.75. The four transformer tuning settings correspond to two effective configurations (settings 0 and 1: learning rate 5e-5; settings 2 and 3: 1e-4). The code and the run records are kept as executed.
