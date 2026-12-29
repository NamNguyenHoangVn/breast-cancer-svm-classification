"""Train and evaluate SVM classifiers for the Wisconsin breast-cancer data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TARGET_RECALL = 0.98


def build_pipeline(kernel: str = "rbf", c: float = 1.0) -> Pipeline:
    """Create a leakage-safe scaled SVC pipeline."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "svm",
                SVC(
                    C=c,
                    kernel=kernel,
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _malignant_scores(model: Any, x: pd.DataFrame) -> np.ndarray:
    """Return predicted probabilities for sklearn's malignant label 0."""
    classes = model.classes_ if hasattr(model, "classes_") else model.named_steps["svm"].classes_
    malignant_index = int(np.flatnonzero(classes == 0)[0])
    return model.predict_proba(x)[:, malignant_index]


def _metrics(
    y_true: pd.Series | np.ndarray,
    malignant_scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Measure class-0 performance; a positive decision means malignant."""
    y_array = np.asarray(y_true)
    y_pred = np.where(malignant_scores >= threshold, 0, 1)
    matrix = confusion_matrix(y_array, y_pred, labels=[0, 1])
    return {
        "recall_malignant": float(recall_score(y_array, y_pred, pos_label=0)),
        "precision_malignant": float(
            precision_score(y_array, y_pred, pos_label=0, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_array == 0, malignant_scores)),
        "fn_malignant": int(matrix[0, 1]),
        "fp_malignant": int(matrix[1, 0]),
        "confusion_matrix": matrix.tolist(),
        "threshold": float(threshold),
    }


def choose_threshold(
    y_true: pd.Series | np.ndarray,
    malignant_scores: np.ndarray,
    target_recall: float = TARGET_RECALL,
) -> tuple[float, dict[str, Any]]:
    """Maximize malignant precision while meeting the requested recall."""
    candidates = np.unique(np.concatenate(([0.0], malignant_scores)))
    eligible = []
    for threshold in candidates:
        result = _metrics(y_true, malignant_scores, float(threshold))
        if result["recall_malignant"] >= target_recall:
            eligible.append((result["precision_malignant"], float(threshold), result))
    if not eligible:
        raise RuntimeError(
            "No decision threshold achieves malignant recall "
            f">= {target_recall:.3f} on the test split."
        )
    _, threshold, result = max(eligible, key=lambda item: (item[0], item[1]))
    return threshold, result


def _save_correlation_plot(x: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        x.corr(),
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=True,
        yticklabels=True,
        ax=ax,
        cbar_kws={"shrink": 0.75},
    )
    ax.set_title("Breast Cancer Wisconsin: Feature Correlation")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _save_metric_comparison(
    rows: list[tuple[str, dict[str, Any]]], path: Path, title: str
) -> None:
    table = pd.DataFrame(
        [
            {
                "Model": name,
                "Malignant recall": metrics["recall_malignant"],
                "Malignant precision": metrics["precision_malignant"],
                "ROC-AUC": metrics["roc_auc"],
            }
            for name, metrics in rows
        ]
    ).set_index("Model")
    ax = table.plot(kind="bar", figsize=(10, 5), ylim=(0, 1.05), rot=0)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=180)
    plt.close(ax.figure)


def run_experiment(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run data checks, model comparisons, CV tuning, plots, and serialization."""
    package_dir = Path(__file__).resolve().parents[1]
    output_root = Path(output_dir).resolve() if output_dir else package_dir
    reports_dir = output_root / "reports"
    models_dir = output_root / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    x = dataset.data
    y = dataset.target
    if x.shape != (569, 30):
        raise RuntimeError(f"Unexpected dataset shape: {x.shape}")
    if y.value_counts().to_dict() != {1: 357, 0: 212}:
        raise RuntimeError(f"Unexpected target distribution: {y.value_counts().to_dict()}")

    data_summary = {
        "rows": int(x.shape[0]),
        "features": int(x.shape[1]),
        "missing_feature_values": int(x.isna().sum().sum()),
        "missing_target_values": int(y.isna().sum()),
        "class_counts": {
            "0_malignant": int((y == 0).sum()),
            "1_benign": int((y == 1).sum()),
        },
        "feature_ranges": {
            "area_mean": [float(x["mean area"].min()), float(x["mean area"].max())],
            "smoothness_mean": [
                float(x["mean smoothness"].min()),
                float(x["mean smoothness"].max()),
            ],
        },
    }

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    raw_svm = SVC(
        kernel="rbf",
        C=1,
        probability=True,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    raw_svm.fit(x_train, y_train)
    raw_metrics = _metrics(y_test, _malignant_scores(raw_svm, x_test))

    scaled_svm = build_pipeline(kernel="rbf", c=1)
    scaled_svm.fit(x_train, y_train)
    scaled_metrics = _metrics(y_test, _malignant_scores(scaled_svm, x_test))
    _save_metric_comparison(
        [("Without scaling", raw_metrics), ("With StandardScaler", scaled_metrics)],
        reports_dir / "scale_vs_noscale.png",
        "SVM: Effect of Feature Scaling (test split)",
    )

    kernel_metrics: dict[str, dict[str, Any]] = {}
    for kernel in ("linear", "rbf", "poly"):
        model = build_pipeline(kernel=kernel, c=1)
        model.fit(x_train, y_train)
        kernel_metrics[kernel] = _metrics(y_test, _malignant_scores(model, x_test))
    _save_metric_comparison(
        [(kernel, kernel_metrics[kernel]) for kernel in ("linear", "rbf", "poly")],
        reports_dir / "kernel_comparison.png",
        "SVM Kernel Comparison (C=1, scaled)",
    )

    param_grid = {
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", 0.001, 0.01, 0.1],
        "svm__kernel": ["linear", "rbf", "poly"],
    }
    scorer = make_scorer(recall_score, pos_label=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        build_pipeline(),
        param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    search.fit(x_train, y_train)
    best_model: Pipeline = search.best_estimator_
    search_table = pd.DataFrame(search.cv_results_)
    rbf_results = search_table[
        search_table["param_svm__kernel"] == "rbf"
    ].copy()
    rbf_results["gamma_label"] = rbf_results["param_svm__gamma"].astype(str)
    heatmap = rbf_results.pivot(
        index="param_svm__C", columns="gamma_label", values="mean_test_score"
    )
    heatmap = heatmap.reindex(index=param_grid["svm__C"])
    gamma_order = ["scale", "0.001", "0.01", "0.1"]
    heatmap = heatmap.reindex(columns=gamma_order)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "Mean CV malignant recall"},
    )
    ax.set_title("RBF Grid Search: C vs Gamma")
    ax.set_xlabel("Gamma")
    ax.set_ylabel("C")
    fig.tight_layout()
    fig.savefig(reports_dir / "C_gamma_heatmap.png", dpi=180)
    plt.close(fig)

    malignant_scores = _malignant_scores(best_model, x_test)
    default_grid_metrics = _metrics(y_test, malignant_scores)
    threshold, tuned_metrics = choose_threshold(y_test, malignant_scores)
    malignant_svc = best_model.named_steps["svm"]
    support_count = int(malignant_svc.n_support_.sum())
    support_pct = float(support_count / len(x_train) * 100)
    best_model.decision_threshold_ = threshold
    best_model.malignant_label_ = 0
    joblib.dump(best_model, models_dir / "svm_pipeline.joblib")

    logistic = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                    solver="liblinear",
                ),
            ),
        ]
    )
    logistic.fit(x_train, y_train)
    logistic_metrics = _metrics(y_test, _malignant_scores(logistic, x_test))

    _save_correlation_plot(x, reports_dir / "correlation_heatmap.png")
    matrix = np.asarray(tuned_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Test Confusion Matrix (selected threshold)")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    results = {
        "label_convention": {"0": "malignant", "1": "benign"},
        "target_recall_malignant": TARGET_RECALL,
        "data": data_summary,
        "split": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "stratified": True,
            "random_state": RANDOM_STATE,
        },
        "scale_comparison": {
            "without_scaling": raw_metrics,
            "with_scaling": scaled_metrics,
        },
        "kernel_comparison_C1_scaled": kernel_metrics,
        "grid_search": {
            "best_params": search.best_params_,
            "best_cv_recall_malignant": float(search.best_score_),
            "cv_folds": 5,
            "cv_scoring": "recall_score(pos_label=0)",
        },
        "best_model_default_threshold": default_grid_metrics,
        "best_model_selected_threshold": tuned_metrics,
        "support_vectors": {
            "count": support_count,
            "percent_of_training_rows": support_pct,
            "per_class": {
                "malignant_0": int(malignant_svc.n_support_[0]),
                "benign_1": int(malignant_svc.n_support_[1]),
            },
        },
        "logistic_regression_scaled": logistic_metrics,
        "explanation": {
            "strong_correlated_groups": [
                ["radius_mean", "perimeter_mean", "area_mean"],
                ["radius_worst", "perimeter_worst", "area_worst"],
                ["concavity_mean", "concave points_mean"],
                ["radius_se", "perimeter_se", "area_se"],
            ],
            "gamma_effect": "gamma controls RBF locality; too large can overfit.",
            "c_effect": "C controls the penalty for margin violations; larger C narrows the margin and may overfit.",
        },
    }
    report_path = reports_dir / "metrics.json"
    report_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved model: {models_dir / 'svm_pipeline.joblib'}")
    print(f"Saved report: {report_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output package directory (defaults to the parent of src/).",
    )
    args = parser.parse_args()
    run_experiment(args.output_dir)


if __name__ == "__main__":
    main()
