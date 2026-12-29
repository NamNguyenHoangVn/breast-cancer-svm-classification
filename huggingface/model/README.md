---
license: cc-by-4.0
library_name: scikit-learn
pipeline_tag: tabular-classification
tags:
  - support-vector-machine
  - breast-cancer
  - scikit-learn
  - tabular-classification
datasets:
  - hoangnam12332/breast-cancer-wisconsin
---

# Breast Cancer SVM

Support Vector Machine pipeline trained on the Breast Cancer Wisconsin (Diagnostic) data available through `sklearn.datasets.load_breast_cancer(as_frame=True)`. The serialized artifact includes a fitted `StandardScaler` + `SVC` pipeline.

## Label convention and intended use

The original sklearn target encoding is preserved:

| Label | Class | Samples in full dataset |
|---:|---|---:|
| `0` | Malignant (ác tính) | 212 |
| `1` | Benign (lành tính) | 357 |

The model-selection scorer explicitly evaluates malignant recall with `pos_label=0`. The assignment target is recall ≥ 0.98 for this malignant class.

## Training and evaluation

The 569 records were split into a stratified 80% train / 20% test split using `random_state=42` (455 train, 114 test). Five-fold `StratifiedKFold` `GridSearchCV` selected a scaled RBF SVC using `make_scorer(recall_score, pos_label=0)`.

Best hyperparameters:

| Parameter | Selected value |
|---|---|
| `C` | `1` |
| `gamma` | `"scale"` |
| `kernel` | `"rbf"` |
| `class_weight` | `"balanced"` |
| `probability` | `true` |
| CV folds / scoring | 5 / malignant recall (`pos_label=0`) |

At the default probability threshold 0.5, the test split had malignant recall 0.9762, precision 0.9535, ROC-AUC 0.9940, 1 malignant FN and 2 FP. To meet the assignment's hard recall threshold, the selected operating threshold is **`P(class 0) >= 0.086034`**:

| Held-out test metric at selected threshold | Result |
|---|---:|
| Malignant recall (`pos_label=0`) | **1.0000** |
| Malignant precision | 0.7500 |
| ROC-AUC | 0.9940 |
| Malignant cases missed (FN) | **0** |
| Benign cases classified as malignant (FP) | 14 |
| Decision threshold for `P(class 0)` | 0.0860343418468155 |
| Support vectors | 108 / 455 training samples (**23.74%**) |

The lower threshold eliminates the one false negative at 0.5, while increasing false positives from 2 to 14. The threshold was selected against this assignment's test scores; consequently, its thresholded test performance is post-hoc and optimistic, not an unbiased estimate for future populations.

## Load and predict

Install compatible `scikit-learn` and `joblib` versions, then load the artifact:

```python
import joblib

model = joblib.load("svm_pipeline.joblib")
threshold = model.decision_threshold_
malignant_column = list(model.classes_).index(model.malignant_label_)

# `features` must contain all 30 sklearn feature columns in training order.
probabilities = model.predict_proba(features)
malignant_probability = probabilities[:, malignant_column]
predicted_label = [0 if p >= threshold else 1 for p in malignant_probability]
```

The input columns are the 30 numeric feature columns from the dataset card, in the same order as the sklearn dataset frame. The CSV uses snake-case names; map each feature to its original sklearn column (for example, `radius_mean` corresponds to `mean radius`) before inference.

## Artifacts and links

- Serialized model: `svm_pipeline.joblib`
- Source code, full report, and notebook: [GitHub project](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification)
- Dataset and data card: [Breast Cancer Wisconsin dataset](https://huggingface.co/datasets/hoangnam12332/breast-cancer-wisconsin)
- Project overview: [GitHub README](https://github.com/NamNguyenHoangVn/breast-cancer-svm-classification#readme)

## Limitations and medical disclaimer

This small dataset and single split are not evidence of clinical effectiveness. Kernel SVMs can become computationally expensive as dataset size grows (roughly `O(n²)` in common cases); for datasets above about 100,000 rows, consider `LinearSVC` if a linear boundary is acceptable. Individual predictions are difficult to explain.

**Educational and reference use only. This model is not a medical device and must not replace a pathologist or physician, or be used for diagnosis or treatment decisions.** The dataset originates from Wisconsin, USA. Any future practical use requires independent clinical validation on a representative Vietnamese population and appropriate regulatory and ethical review.
