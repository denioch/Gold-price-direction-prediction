"""Chronological holdout and walk-forward evaluation for gold direction models."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models import build_models


BASELINE = "Always Up (baseline)"
RAW_LOGISTIC_REGRESSION = "Logistic Regression (raw data)"
RAW_FEATURES = ["Price", "Open", "High", "Low"]
EXCLUDED_COLUMNS = {"Target", "Date", "Change %"}
METRICS = [
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC AUC",
]
COLORS = ["#9c9c9c", "#257de0", "#f47230", "#00b894", "#ee7fac"]


def select_features(data: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Create engineered and raw feature sets, excluding target and date columns."""
    required = {"Date", "Target", *RAW_FEATURES}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Data is missing required columns: {sorted(missing)}")
    if data["Target"].isna().any():
        raise ValueError("Target values must not be missing.")
    if not data["Target"].isin([0, 1]).all():
        raise ValueError("Target values must be binary (0 or 1).")

    engineered = data.drop(
        columns=[column for column in EXCLUDED_COLUMNS if column in data.columns]
    ).select_dtypes(include="number")
    raw = data[RAW_FEATURES].select_dtypes(include="number")
    if engineered.empty or raw.empty:
        raise ValueError("Both feature sets must contain numeric features.")
    if engineered.isna().any().any() or raw.isna().any().any():
        raise ValueError("Features must not contain missing values.")

    labels = data["Target"].astype(int)
    return {"engineered": engineered, "raw": raw}, labels


def build_all_models() -> dict:
    """Return each model alongside the feature set it should use."""
    models = {
        BASELINE: (DummyClassifier(strategy="constant", constant=1), "raw"),
        RAW_LOGISTIC_REGRESSION: (
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=42),
            ),
            "raw",
        ),
    }
    for name, model in build_models().items():
        models[name] = (model, "engineered")
    return models


def score(y_true, y_pred, y_prob) -> dict:
    """Calculate classification metrics, including ranking quality."""
    if np.unique(y_true).size != 2:
        raise ValueError("Evaluation data must contain both target classes for ROC AUC.")
    auc = 0.5 if np.unique(y_prob).size == 1 else roc_auc_score(y_true, y_prob)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC AUC": auc,
    }


def fit_predict(model, X_train, y_train, X_test):
    """Fit a fresh estimator and return test labels and positive-class probabilities."""
    fitted_model = clone(model)
    fitted_model.fit(X_train, y_train)
    return (
        fitted_model.predict(X_test),
        fitted_model.predict_proba(X_test)[:, 1],
    )


def holdout_evaluation(features: dict, labels: pd.Series, test_fraction: float):
    """Evaluate on the latest dates, leaving a one-row gap for next-day targets."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    row_count = len(labels)
    split = int(row_count * (1 - test_fraction))
    if split < 3 or split >= row_count:
        raise ValueError("Not enough rows for the requested train/test split.")

    train_indices = np.arange(0, split - 1)
    test_indices = np.arange(split, row_count)
    y_train = labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]

    rows = []
    matrices = {}
    curves = {}
    for name, (model, feature_set) in build_all_models().items():
        X = features[feature_set]
        predictions, probabilities = fit_predict(
            model,
            X.iloc[train_indices],
            y_train,
            X.iloc[test_indices],
        )
        rows.append(
            {"Model": name, **score(y_test, predictions, probabilities)}
        )
        matrices[name] = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )
        curves[name] = roc_curve(y_test, probabilities)

    return pd.DataFrame(rows), matrices, curves, (train_indices, test_indices)


def walk_forward_evaluation(
    features: dict,
    labels: pd.Series,
    folds: int,
    training_end: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding-window CV only within the pre-holdout training period."""
    if folds < 2:
        raise ValueError("At least two walk-forward folds are required.")
    if training_end < 1 or training_end > len(labels):
        raise ValueError("training_end must select a non-empty training prefix.")

    training_labels = labels.iloc[:training_end]
    splitter = TimeSeriesSplit(n_splits=folds, gap=1)
    records = []
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(training_labels), start=1
    ):
        y_train = training_labels.iloc[train_indices]
        y_test = training_labels.iloc[test_indices]
        for name, (model, feature_set) in build_all_models().items():
            X = features[feature_set].iloc[:training_end]
            predictions, probabilities = fit_predict(
                model,
                X.iloc[train_indices],
                y_train,
                X.iloc[test_indices],
            )
            records.append(
                {
                    "Model": name,
                    "Fold": fold,
                    **score(y_test, predictions, probabilities),
                }
            )

    per_fold = pd.DataFrame(records)
    summary = per_fold.groupby("Model", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [
        f"{metric} {statistic}" for metric, statistic in summary.columns
    ]
    return per_fold, summary.reset_index()


def select_model(cv_summary: pd.DataFrame, holdout: pd.DataFrame) -> str:
    """Select by mean walk-forward ROC AUC and report holdout context."""
    candidates = cv_summary[cv_summary["Model"] != BASELINE]
    if candidates.empty:
        raise ValueError("No trained models are available for model selection.")

    best = candidates.sort_values("ROC AUC mean", ascending=False).iloc[0]
    base_cv = cv_summary.set_index("Model").loc[BASELINE]
    base_holdout = holdout.set_index("Model").loc[BASELINE]
    best_holdout = holdout.set_index("Model").loc[best["Model"]]

    auc_margin = best["ROC AUC mean"] - 0.5
    auc_clear_of_fold_variation = auc_margin > best["ROC AUC std"]
    beats_baseline = best_holdout["Accuracy"] > base_holdout["Accuracy"]
    if auc_clear_of_fold_variation and beats_baseline:
        verdict = (
            "The selected model's mean cross-validation AUC is more than one "
            "fold standard deviation above chance and it beats the always-up "
            "baseline on holdout accuracy. This is descriptive evidence, not a "
            "statistical significance test."
        )
    elif auc_clear_of_fold_variation:
        verdict = (
            "The selected model's mean cross-validation AUC is more than one "
            "fold standard deviation above chance, but it does not beat the "
            "always-up baseline on holdout accuracy. This is descriptive evidence, "
            "not a statistical significance test."
        )
    else:
        verdict = (
            "The selected model's cross-validation AUC advantage over chance is "
            "within one fold standard deviation; these results do not show a "
            "consistent predictive edge."
        )

    lines = [
        f"Selected model: {best['Model']}",
        "",
        "Selection rule: highest mean ROC AUC across training-only "
        "walk-forward folds (baseline excluded).",
        "",
        "Walk-forward (mean +/- standard deviation across folds):",
    ]
    for _, row in cv_summary.iterrows():
        lines.append(
            f"  {row['Model']:<36} AUC {row['ROC AUC mean']:.3f} +/- "
            f"{row['ROC AUC std']:.3f}   "
            f"Acc {row['Accuracy mean']:.3f}   "
            f"BalAcc {row['Balanced Accuracy mean']:.3f}   "
            f"F1 {row['F1 mean']:.3f}"
        )
    lines.extend(
        [
            "",
            f"Holdout accuracy: {best_holdout['Accuracy']:.3f} vs always-up "
            f"baseline {base_holdout['Accuracy']:.3f} "
            f"({best_holdout['Accuracy'] - base_holdout['Accuracy']:+.3f}).",
            f"Training-only walk-forward accuracy vs baseline: "
            f"{best['Accuracy mean'] - base_cv['Accuracy mean']:+.3f}.",
            f"Mean walk-forward AUC is {auc_margin:+.3f} above chance (0.5).",
            "",
            verdict,
        ]
    )
    return "\n".join(lines)


def plot_metric_comparison(holdout: pd.DataFrame, output_path: Path) -> None:
    """Save grouped holdout metric bars for all evaluated models."""
    metrics = ["Accuracy", "Balanced Accuracy", "F1", "ROC AUC"]
    models = holdout["Model"].tolist()
    x_values = np.arange(len(metrics))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(11, 6))
    for index, (color, name) in enumerate(zip(COLORS, models)):
        values = holdout.set_index("Model").loc[name, metrics].to_numpy(dtype=float)
        axis.bar(
            x_values + (index - (len(models) - 1) / 2) * width,
            values,
            width * 0.92,
            color=color,
            label=name,
        )
    axis.axhline(0.5, color="#1a1a1a", linewidth=1, linestyle="--", label="Chance")
    axis.set_xticks(x_values, metrics)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score on held-out period")
    axis.set_title("Model comparison, held-out period")
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_matrices(matrices: dict, output_path: Path) -> None:
    """Save row-normalized confusion matrices with raw counts in each cell."""
    if not matrices:
        raise ValueError("At least one confusion matrix is required.")

    figure, axes = plt.subplots(
        1, len(matrices), figsize=(3.8 * len(matrices), 4.2), squeeze=False
    )
    labels = ["Down (0)", "Up (1)"]
    for axis, (name, values) in zip(axes.ravel(), matrices.items()):
        matrix = np.asarray(values)
        if matrix.shape != (2, 2) or (matrix < 0).any():
            raise ValueError(f"Confusion matrix for {name!r} must be a 2-by-2 count matrix.")
        shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                share = shares[row, column]
                axis.text(
                    column,
                    row,
                    f"{share:.0%}\n({int(matrix[row, column])})",
                    ha="center",
                    va="center",
                    color="white" if share > 0.6 else "#1a1a1a",
                )
        axis.set_xticks([0, 1], labels)
        axis.set_yticks([0, 1], labels)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name, fontsize=9)
    figure.suptitle("Confusion matrices, held-out period (row %, count)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_roc_curves(curves: dict, output_path: Path) -> None:
    """Save holdout ROC curves, excluding the constant-score baseline."""
    figure, axis = plt.subplots(figsize=(6, 5.5))
    axis.plot([0, 1], [0, 1], color="#c8c8c8", linewidth=1, linestyle="--", label="Chance")
    for color, (name, (false_positive_rate, true_positive_rate, _)) in zip(
        COLORS, curves.items()
    ):
        if name != BASELINE:
            axis.plot(
                false_positive_rate,
                true_positive_rate,
                color=color,
                linewidth=2,
                label=name,
            )
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curves, held-out period")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(color="#e6e6e6", linewidth=0.8)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def run(
    data: pd.DataFrame,
    results_dir: Path,
    test_fraction: float = 0.2,
    folds: int = 5,
) -> str:
    """Evaluate features and save holdout, cross-validation, and plot outputs."""
    if "Date" not in data.columns:
        raise ValueError("Data must include a 'Date' column.")
    ordered_data = data.copy()
    ordered_data["Date"] = pd.to_datetime(ordered_data["Date"])
    ordered_data = ordered_data.sort_values("Date").reset_index(drop=True)
    features, labels = select_features(ordered_data)

    holdout, matrices, curves, (train_indices, test_indices) = holdout_evaluation(
        features, labels, test_fraction
    )
    cv_training_end = int(len(labels) * (1 - test_fraction)) - 1
    _, cv_summary = walk_forward_evaluation(
        features, labels, folds, cv_training_end
    )
    selection = select_model(cv_summary, holdout)

    results_dir.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(results_dir / "model_metrics.csv", index=False)
    cv_summary.to_csv(results_dir / "cv_metrics.csv", index=False)
    plot_metric_comparison(holdout, results_dir / "model_comparison.png")
    plot_confusion_matrices(matrices, results_dir / "confusion_matrices.png")
    plot_roc_curves(curves, results_dir / "roc_curves.png")

    dates = ordered_data["Date"]
    report_header = (
        f"Rows: {len(ordered_data)}  |  features: "
        f"{features['engineered'].shape[1]} engineered, "
        f"{features['raw'].shape[1]} raw\n"
        f"Train: {dates.iloc[train_indices[0]].date()} to "
        f"{dates.iloc[train_indices[-1]].date()}  |  "
        f"Test: {dates.iloc[test_indices[0]].date()} to "
        f"{dates.iloc[test_indices[-1]].date()}\n"
        f"Share of Up days in test period: {labels.iloc[test_indices].mean():.3f}\n"
    )
    report = f"{report_header}\n{selection}\n"
    (results_dir / "model_selection.txt").write_text(report, encoding="utf-8")

    print("Holdout metrics:")
    print(holdout.round(3).to_string(index=False))
    print()
    print(report)
    return report
