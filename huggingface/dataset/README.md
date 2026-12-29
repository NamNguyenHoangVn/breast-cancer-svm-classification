---
license: cc-by-4.0
task_categories:
  - tabular-classification
language:
  - en
size_categories:
  - n<1K
pretty_name: Breast Cancer Wisconsin (Diagnostic)
tags:
  - breast-cancer
  - diagnostic
  - tabular
---

# Breast Cancer Wisconsin (Diagnostic)

This repository provides a CSV export of the dataset returned by `sklearn.datasets.load_breast_cancer(as_frame=True)`. It contains **569 rows × 30 numeric feature columns**, plus the integer target column `target`.

## Source and license

- **Source:** [UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **Original dataset:** Wisconsin Diagnostic Breast Cancer (WDBC); features describe nuclei computed from digitized fine needle aspirate images of breast masses.
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), as specified by UCI. Please retain attribution to UCI and the original dataset creators when redistributing.
- The sklearn CSV contains the 30 continuous measurements and encoded target, without the original case identifier. Feature names are normalized to snake case (`radius_mean`, `radius_se`, `radius_worst`, etc.); `target` retains sklearn's integer encoding.

## Target labels

The convention matches scikit-learn:

| `target` | Diagnosis | Number of rows |
|---:|---|---:|
| `0` | Malignant (ác tính) | 212 |
| `1` | Benign (lành tính) | 357 |

## Features and scale

The 30 columns represent 10 nuclear characteristics—radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension—each summarized as mean, standard error (`_se`), and worst value (`_worst`).

Feature magnitudes vary considerably: `area_mean` ranges from **143.5 to 2501.0**, while `smoothness_mean` ranges from **0.05263 to 0.1634**. Standardize numeric inputs inside a training-only pipeline for scale-sensitive models such as SVM; never fit preprocessing on the complete dataset before evaluation.

## Files

- `breast_cancer_wisconsin.csv` — 569 data rows plus header; UTF-8 CSV, no dataframe index, integer `target`.

## Links

- Source code and reproducible training workflow: [GitHub project](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification)
- Trained SVM pipeline: [Hugging Face Model](https://huggingface.co/hoangnam12332/breast-cancer-svm)
- [GitHub project README](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification#readme)

## Ethical and medical note

This dataset contains medical diagnostic measurements. It is supplied for educational and research use, not for individual clinical diagnosis or treatment. It originates from a US population and should not be assumed representative of the Vietnamese population.
