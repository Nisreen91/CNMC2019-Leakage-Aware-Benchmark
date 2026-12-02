# Changes made after the experiments (publication and portability only)

All reported results were produced with `leap_code.zip` v3
(SHA-256 924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95). The library in `leap/src` is byte-identical
to that archive. The following changes were made when the code was prepared for this repository (December 2026).
None of them changes a computation, a setting, a seed, a split, or a reported number.

| File | Change |
|---|---|
| `scripts/full_analysis.py` | Imports the library from `leap/src` instead of extracting `leap_code.zip` to a hard-coded folder. Usage text updated. |
| `scripts/run_classical.py` | Workspace and cache paths are read from `LEAP_WS` / `LEAP_LOCAL` instead of hard-coded paths; imports `leap/src`; creates the environment-log folder if missing. |
| `scripts/run_complexity.py` | Import path only. |
| `scripts/make_figs.py` | Import path only. Supplementary Fig. S1 now shows training loss and inner-validation log-loss in addition to inner-validation AUROC (all read from the saved per-epoch logs). The horizontal jitter of points in Supplementary Fig. S2 uses a deterministic hash (`zlib.crc32`) instead of Python's randomized `hash`, so the figure is reproducible; plotted values are unchanged. Figures 2 to 4 are pixel-identical to the earlier output. |
| `scripts/make_figure1.py` | Output path given as an argument. |
| `scripts/prelim_eval.py` | Uses `leap/src` when the workspace holds no `leap_code.zip`; otherwise unchanged (archive hash checked as before). |
| `scripts/holdout_effect_holm.py` | New. Holm adjustment of the 11 saved hold-out-effect p-values (arithmetic only). |
| `scripts/verify_code.py`, `leap/CODE_ARCHIVE_MANIFEST.json` | New. Verify `leap/` against the run archive. |
| `leap/LEAP_Framework_Specification.md` | A personal e-mail address was removed from one heading (documentation only). This is the only file that differs from the archive. |
| `leap/README_code.md` | The archive's `README.md`, renamed to avoid a clash with this README; content identical. |
| `outputs/` | Saved registry, curves, environment log, predictions, manifest, and splits, arranged in the workspace layout the library expects (`03_Data`, `06_Predictions`, `08_Logs`). Files are unchanged. |

## Correction after publication (1 December 2026)

Figure and supplementary-table numbers were made sequential in order of first citation in the revised manuscript.
No numerical result, setting, or image content changed.

| File | Change |
|---|---|
| `results/figures/Figure2_leakage.png` → `results/figures/Figure3_leakage.png` | Renamed only (the leakage figure is now Figure 3). Image unchanged. |
| `results/figures/Figure3_reliability.png` → `results/figures/Figure2_reliability.png` | Renamed only (the reliability diagrams are now Figure 2). Image unchanged. |
| `scripts/make_figs.py` | Output file names and two comments updated to the new figure numbers. |
| `scripts/class_weights.py`, `results/analysis_addendum/class_weights_by_training_split.csv` | New. Class weights of each training split (Supplementary Table S3), computed from the saved splits and labels. |
| `README.md` | Lists the class-weight script and output. |

Supplementary tables of the revised manuscript are numbered S1 to S11 in order of first citation; the repository files are not named by table number, so no other file changed.

## Figure 1 redesign (1 December 2026)

Figure 1 of the revised manuscript was redesigned. No numerical result, setting, or other figure changed.

| File | Change |
|---|---|
| `scripts/make_figure1.py` | Rewritten for the new Figure 1. It now reads the dataset archive (hash checked) and `outputs/03_Data/manifest.csv` to show real, unaltered C-NMC 2019 cell images chosen with a fixed seed (`numpy.random.default_rng(2019)`), and writes PNG (600 dpi), PDF, and SVG. The earlier version remains in the history. |
| `results/figures/Figure1.png` | Replaced by the new Figure 1. |
| `results/figures/Figure1_cells_used.txt` | New. The development and hold-out images shown in Figure 1, with their archive paths and challenge IDs. |
| `README.md` | Updated command for Figure 1. |

## Release v2.0.1 (1 December 2026)

Patch release for the final revised manuscript. It contains the figure renumbering and the Figure 1 redesign described above. No experiment was rerun, and no setting, prediction, or numerical result changed.

| Change | Details |
|---|---|
| Version metadata | `CITATION.cff`, `.zenodo.json`, and `README.md` now refer to v2.0.1. This release is archived on Zenodo as a new version with DOI 10.5281/zenodo.24735673; v2.0.0 keeps DOI 10.5281/zenodo.24730741, and 10.5281/zenodo.24730740 resolves to the latest version. |
| Table numbering | The pre-specified paired comparisons (former Table 5) are now Supplementary Table S12 of the revised manuscript; the supplementary tables are numbered S1 to S12. No repository file is named by table number, so no file changed. |

## Release v2.0.2 (1 December 2026)

Documentation and comments only; code, settings, and results unchanged. Archived on Zenodo with DOI 10.5281/zenodo.24736249.

| File | Change |
|---|---|
| `leap/LEAP_Framework_Specification.md` | Internal submission ID and planning notes removed; reviewer-comment labels removed; planned and completed run counts stated separately (363 GPU runs; 96 classical fits completed, compared with about 140 estimated in the plan). |
| `scripts/full_analysis.py`, `scripts/verify_code.py` | Comments only. |
| `leap/notebooks/LEAP_Classical.ipynb` | One sentence in the introductory text corrected. |
| `CITATION.cff`, `.zenodo.json`, `README.md` | Version 2.0.2 and its Zenodo DOI. |
