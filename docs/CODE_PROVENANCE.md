# Code provenance

Three versions of the code archive `leap_code.zip` were used for the 459 runs (363 GPU runs and 96 classical fits). Each
GPU session logged the SHA-256 of its archive; runs were assigned to sessions by their start times.

| Version | SHA-256 | Runs |
|---|---|---|
| v1 | `d14baf901ebe8cf30df9c5b34ad81010ff3699ae56bd61d2daa0496bf16a7db4` | 56 GPU runs (E0a) |
| v2 | `2e62b7ca7f461b1524e5930b8b936febcd7a60e370240ccbd24fad7fed1ba348` | 93 GPU runs (E0a: 4; E0b: 60; E1: 29) |
| v3 | `924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95` | 214 GPU runs (E1: 31; E2: 60; E3: 120; VITREF: 3), all 96 classical fits, and all analyses |

The code for the models, configuration, data, and splits is identical in all three versions. From v1 to v2, `train.py` and
`classical.py` changed only in completion checks and file-size records. From v2 to v3, only `evaluate.py` (float64 and a
numerically stable sigmoid) and the documentation changed. All reported results were computed with v3.
`leap/CODE_ARCHIVE_MANIFEST.json` lists the SHA-256 of every file in v3, and `python scripts/verify_code.py` checks the
files in `leap/` against it. The SHA-256 of v3 is recorded in every analysis log.

## Library (`leap/`)

| Path | Relation to archive v3 |
|---|---|
| `leap/src/leap/` (except `config.py`), `leap/tests/`, `leap/requirements.txt` | Byte-identical. |
| `leap/src/leap/config.py` | Identical except the default workspace path (`LEAP_WS`), which is used only when `LEAP_WS` is not set; all scripts set it. `scripts/verify_code.py` confirms that restoring the archived default path reproduces the archived file exactly. |
| `leap/README_code.md` | Library documentation (layout, run order, implementation decisions). The implementation decisions are those of the archive. |
| `leap/LEAP_Framework_Specification.md` | Analysis specification, fixed before the experiments (26 November 2026). Personal contact details were removed; the protocol text is unchanged. One specified factor, layer-wise decay for the transformers, had no effect in the runs (`leap/README_code.md`, item 11). |
| `leap/notebooks/LEAP_Runner.ipynb` | Notebook used to execute the 363 GPU runs in Colab. It is not part of the archive; each session loads the library from the archive and logs its SHA-256. |

The library exactly as executed, including the archived default paths, is preserved in release v2.0.0 of this repository
(Zenodo DOI 10.5281/zenodo.24730741).

## Scripts (`scripts/`)

The scripts read the saved outputs in `outputs/` and import the library from `leap/src`. They do not train models.

| Script | Function |
|---|---|
| `full_analysis.py` | Metrics per run, mean ± SD over seeds, leakage quantities, paired two-level bootstrap tests, Platt parameters. |
| `holdout_effect_holm.py` | Holm adjustment of the 11 hold-out-effect p-values (arithmetic on the saved bootstrap results). |
| `class_weights.py` | Class weights of each training split. |
| `partition_composition.py` | Composition of all partitions of both arms; hyperparameter selection and early stopping. |
| `subject_level_analysis.py` | Subject-weighted cell-level metrics; predicted probabilities of development versus hold-out subjects. |
| `confusion_matrices.py` | Cell- and subject-level confusion matrices on the hold-out set. |
| `make_figure1.py`, `make_figure2_confusion.py`, `make_figs.py` | Figure 1, Figure 2, and Figures 3 to 5 with Supplementary Figures S1 to S3. |
| `integrity_and_metrics.py` | Integrity check of all runs; per-seed metrics at cell and subject level (development and hold-out, calibrated and uncalibrated). |
| `run_classical.py`, `run_complexity.py` | Classical fits and complexity measurement (these require the dataset). |
| `verify_code.py` | Check of `leap/` against code archive v3. |

`subject_level_analysis.py` and `confusion_matrices.py` reconstruct calibration, thresholds, and hold-out aggregation
with the unchanged library functions and stop with an error if any reconstructed value differs from
`results/analysis/per_run_metrics.csv` by more than 1e-9.

## Outputs (`outputs/`)

The run registry, per-epoch curves, environment record, saved predictions, manifest, and splits are the files written
during the runs, arranged in the workspace layout that the library expects (`03_Data`, `06_Predictions`, `08_Logs`).
Model checkpoints are not included because of their size; all reported results are computed from the saved logits.
