# C-NMC 2019 Leakage-Aware Benchmark

[![arXiv](https://img.shields.io/badge/arXiv-2606.24944-b31b1b.svg)](https://arxiv.org/abs/2606.24944)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Leakage-aware and reliability-focused benchmark for **Acute Lymphoblastic Leukemia (ALL) classification** on the **C-NMC 2019** dataset using classical machine learning, convolutional neural networks, and Vision Transformers.

This repository contains the implementation associated with:

**A Leakage-Aware Comparative Benchmark of Machine Learning, Deep Learning, and Transformer Models for Reliable Leukemia Detection**

📄 [Read the preprint on arXiv](https://arxiv.org/abs/2606.24944)

---

## Overview

Automated classification of Acute Lymphoblastic Leukemia (ALL) from peripheral blood smear images has achieved very high reported performance. However, evaluation based on random image-level splitting can lead to overly optimistic estimates when images originating from the same patient appear in both training and evaluation sets.

This study develops a **leakage-aware and reliability-focused evaluation framework** for ALL classification on the C-NMC 2019 dataset.

The framework evaluates not only predictive performance but also:

- Subject-disjoint evaluation
- External evaluation on unseen subjects
- Multi-seed model stability
- Probability calibration
- Leakage-induced performance inflation
- Statistical uncertainty
- Model interpretability

The objective is to provide a more rigorous and reproducible benchmark for machine-learning-based leukemia classification.

---

## Dataset

Experiments are conducted using the **C-NMC 2019** dataset.

### Development Set

- **10,661 images**
- **73 subjects**
- ALL: 7,272 images
- Normal: 3,389 images

### External Preliminary-Phase Test Set

- **1,867 images**
- **28 unseen subjects**
- ALL: 1,219 images
- Normal: 648 images

The final challenge test set is not used because its ground-truth labels are not publicly available.

The dataset itself is **not redistributed in this repository**. Users should obtain the C-NMC 2019 data from its official source.

---

## Subject-Disjoint Evaluation Protocol

The primary evaluation protocol is designed to prevent patient-level data leakage.

The development dataset is organized into **three predefined subject-disjoint folds** and evaluated using leave-one-fold-out cross-validation.

The protocol ensures:

- No subject overlap across development folds
- No subject overlap between development and external test data
- External test data are used only for final evaluation

This preserves the patient as the independent experimental unit and provides a more realistic estimate of generalization to unseen subjects.

---

## Models

Five machine-learning and deep-learning approaches are evaluated.

### Classical Machine Learning

Frozen features extracted using EfficientNet-B0 are classified using:

- **LightGBM**
- **RBF-SVM**

### Fine-Tuned Convolutional Neural Networks

- **EfficientNet-B0**
- **EfficientNet-B1**

### Vision Transformer

- **ViT-Tiny**

---

## Multi-Seed Evaluation

To account for stochastic variation during deep-learning training, the deep models are evaluated using three random seeds:

```text
42
123
2024
```

The primary deep-learning results are therefore reported as:

**mean ± standard deviation**

across the three seeds.

The same experimental configuration is maintained across deep models except for architecture-specific components.

---

## Performance Evaluation

Predictive performance is assessed using:

- Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score
- AUROC
- Confusion matrices
- ROC curves

Multi-seed performance is summarized using the mean and standard deviation across training seeds.

---

## Calibration Analysis

Predictive discrimination alone does not indicate whether model probabilities are trustworthy.

The study therefore evaluates probability calibration using:

- **Expected Calibration Error (ECE)**
- **Brier score**
- **Reliability diagrams**
- **Temperature scaling**

Temperature scaling is learned using cross-validation predictions rather than external-test labels.

Reliability diagrams are generated before and after calibration to evaluate changes in predicted probability quality.

---

## Leakage Ablation

A dedicated leakage experiment compares two evaluation strategies:

### Random Image-Level Split

A conventional random image-level split is used as a **leakage-prone baseline**, because cells originating from the same patient may occur in both training and validation partitions.

### Subject-Disjoint Split

The primary evaluation keeps subjects completely separated across partitions.

The AUROC difference between the two protocols is examined to quantify **leakage-induced performance inflation**.

This experiment demonstrates why patient-level separation is essential when evaluating models on datasets containing multiple images or cells from individual subjects.

---

## Statistical Validation

Statistical analysis includes:

- **DeLong test** for AUROC comparisons
- **McNemar test** for paired classification errors
- **Holm correction** for multiple comparisons
- **Patient-level bootstrap confidence intervals**

Bootstrap confidence intervals are generated using **2,000 patient-level resamples**, preserving the patient rather than the individual image as the independent sampling unit.

---

## Interpretability

**Grad-CAM** is used as a qualitative sanity check for the convolutional neural networks.

The resulting visualizations help examine whether model predictions are associated with plausible cellular regions.

Grad-CAM is used for qualitative interpretation and is **not treated as independent evidence of clinical validity**.

---

## Repository Contents

The repository contains the implementation required to reproduce the main analyses, including:

- Dataset preparation
- Subject-disjoint cross-validation
- Classical ML experiments
- CNN training
- Vision Transformer training
- Multi-seed experiments
- External evaluation
- Calibration analysis
- Temperature scaling
- Reliability diagrams
- Leakage ablation
- Statistical testing
- Patient-level bootstrap confidence intervals
- ROC analysis
- Confusion matrices
- Grad-CAM visualization

The primary implementation is provided in the accompanying Jupyter/Colab notebook.

---

## Reproducibility

The deep-learning experiments use the following random seeds:

```python
SEEDS = [42, 123, 2024]
```

To reproduce the experiments:

1. Obtain the C-NMC 2019 dataset from its official source.
2. Configure the dataset paths in the notebook.
3. Install the required Python packages.
4. Run the subject-disjoint training and evaluation pipeline.
5. Run the external evaluation, calibration, leakage, and statistical-analysis sections.

The dataset is intentionally not included in this repository.

---

## Requirements

The implementation uses Python and standard machine-learning/deep-learning libraries, including:

- Python
- NumPy
- pandas
- scikit-learn
- PyTorch
- torchvision
- timm
- LightGBM
- matplotlib
- SciPy

For exact reproducibility, package versions used for the experiments should be specified in `requirements.txt`.

---

## Preprint

The manuscript associated with this repository is available on arXiv:

### A Leakage-Aware Comparative Benchmark of Machine Learning, Deep Learning, and Transformer Models for Reliable Leukemia Detection

📄 **[Read the preprint on arXiv](https://arxiv.org/abs/2606.24944)**

**arXiv:** 2606.24944  
**DOI:** 10.48550/arXiv.2606.24944

> **Note:** The repository reflects the latest multi-seed and patient-level statistical evaluation framework. The arXiv manuscript may be updated as newer manuscript versions become available.

---

## Citation

If you use the code, evaluation framework, or results from this repository, please cite:

```bibtex
@article{albzour2026leakage,
  title   = {A Leakage-Aware Comparative Benchmark of Machine Learning, Deep Learning, and Transformer Models for Reliable Leukemia Detection},
  author  = {Albzour, Nisreen},
  journal = {arXiv preprint arXiv:2606.24944},
  year    = {2026},
  doi     = {10.48550/arXiv.2606.24944}
}
```

The citation information will be updated following journal publication.

---

## Data Availability

The C-NMC 2019 dataset is publicly available through **The Cancer Imaging Archive (TCIA)**.

The dataset is not redistributed through this repository.

This repository provides the code and analysis pipeline for the subject-disjoint evaluation, model development, calibration analysis, leakage ablation, statistical validation, and visualization procedures described in the associated manuscript.

---

## License

This project is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

## Author

**Nisreen Albzour**

Ph.D. Researcher  
Industrial and Systems Engineering  
Binghamton University
