# Code provenance

All 459 runs (363 GPU runs and 96 classical fits) were produced with the code archive `leap_code.zip` v3
(SHA-256 `924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95`). This hash is recorded in every analysis
log. `leap/CODE_ARCHIVE_MANIFEST.json` lists the SHA-256 of every file in that archive, and
`python scripts/verify_code.py` checks the files in `leap/` against it.

## Library (`leap/`)

| Path | Relation to the run archive |
|---|---|
| `leap/src/leap/` (except `config.py`), `leap/tests/`, `leap/requirements.txt` | Byte-identical. |
| `leap/src/leap/config.py` | Identical except the default workspace path (`LEAP_WS`), which is used only when `LEAP_WS` is not set; all scripts set it. `scripts/verify_code.py` confirms that restoring the archived default path reproduces the archived file exactly. |
| `leap/README_code.md` | Library documentation (layout, run order, implementation decisions). The implementation decisions are those of the archive. |
| `leap/LEAP_Framework_Specification.md` | Analysis specification, fixed before the experiments (26 November 2026). Personal contact details were removed; the protocol text is unchanged. |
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
| `make_figs.py`, `make_figure1.py` | Figures 1 to 4 and Supplementary Figures S1 to S3. |
| `integrity_and_metrics.py` | Integrity check of all runs; per-seed metrics at cell and subject level (development and hold-out, calibrated and uncalibrated). |
| `run_classical.py`, `run_complexity.py` | Classical fits and complexity measurement (these require the dataset). |
| `verify_code.py` | Check of `leap/` against the run archive. |

`subject_level_analysis.py` and `confusion_matrices.py` reconstruct calibration, thresholds, and hold-out aggregation
with the unchanged library functions and stop with an error if any reconstructed value differs from
`results/analysis/per_run_metrics.csv` by more than 1e-9.

## Outputs (`outputs/`)

The run registry, per-epoch curves, environment record, saved predictions, manifest, and splits are the files written
during the runs, arranged in the workspace layout that the library expects (`03_Data`, `06_Predictions`, `08_Logs`).
Model checkpoints are not included because of their size; all reported results are computed from the saved logits.
