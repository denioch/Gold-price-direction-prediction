"""Evaluation for the gold price direction models.

Runs every model on the same chronological data and reports:
  * a single held-out test period (the last 20% of dates), and
  * walk-forward cross-validation (TimeSeriesSplit) for a more stable estimate.

Models compared:
  * Always Up (baseline)            - always predicts "up" (gold rises slightly more often)
  * Logistic Regression (raw data)  - only Price/Open/High/Low, the proposal's benchmark
  * Logistic Regression             - engineered features          (from models.py)
  * Logistic Regression + PCA       - engineered features + PCA    (from models.py)
  * XGBoost                         - engineered features          (from models.py)

Outputs (in results/):
  model_metrics.csv        holdout scores; readable by plot_model_comparison.py
  cv_metrics.csv           walk-forward mean and std per model and metric
  model_comparison.png     holdout bar chart
  confusion_matrices.png   holdout confusion matrix per model
  roc_curves.png           holdout ROC curves
  model_selection.txt      chosen model and the reasoning behind the choice

Usage:
  python evaluate.py
  python evaluate.py --test-fraction 0.2 --folds 5
"""

import argparse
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

PROJECT_DIR = Path(__file__).resolve().parent

BASELINE = "Always Up (baseline)"
RAW_LR = "Logistic Regression (raw data)"

# Columns the raw-data benchmark is allowed to see (from the proposal).
RAW_FEATURES = ["Price", "Open", "High", "Low"]

# Never used as model inputs.
# "Change %" is today's % change. It is known at today's close, but it duplicates
# Daily_Return and comes from the source file rather than our feature pipeline,
# so it is excluded to keep the feature set clean.
EXCLUDED_COLUMNS = {"Target", "Date", "Change %"}

METRICS = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1", "ROC AUC"]

# Fixed categorical order (one colour per model, never cycled).
COLORS = ["#9c9c9c", "#257de0", "#f47230", "#00b894", "#ee7fac"]


# --------------------------------------------------------------------------- #
# Data and models
# --------------------------------------------------------------------------- #
def select_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (engineered feature matrix, raw feature matrix)."""
    engineered = data.drop(
        columns=[c for c in EXCLUDED_COLUMNS if c in data.columns]
    ).select_dtypes(include="number")
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Data is missing raw columns: {missing}")
    raw = data[RAW_FEATURES]
    if engineered.isna().any().any() or raw.isna().any().any():
        raise ValueError("Features must not contain missing values.")
    return engineered, raw


def build_all_models() -> dict:
    """Every model to evaluate, mapped to which feature set it uses."""
    models = {
        BASELINE: (DummyClassifier(strategy="constant", constant=1), "raw"),
        RAW_LR: (
            make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
            ),
            "raw",
        ),
    }
    for name, model in build_models().items():
        models[name] = (model, "engineered")
    return models


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score(y_true, y_pred, y_prob) -> dict:
    # ROC AUC is undefined for a constant score (the baseline); 0.5 is chance.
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
    model = clone(model)
    model.fit(X_train, y_train)
    return model.predict(X_test), model.predict_proba(X_test)[:, 1]


def holdout_evaluation(features: dict, y: pd.Series, test_fraction: float):
    """Train on the earliest dates, test on the last `test_fraction` of dates.

    One row is dropped between train and test: the last training row's target
    is built from the first test day's price, so keeping it would leak.
    """
    n = len(y)
    split = int(n * (1 - test_fraction))
    if split < 2 or split >= n:
        raise ValueError("Not enough rows for a train/test split.")
    train_idx = np.arange(0, split - 1)
    test_idx = np.arange(split, n)
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    rows, matrices, curves = [], {}, {}
    for name, (model, feature_set) in build_all_models().items():
        X = features[feature_set]
        pred, prob = fit_predict(model, X.iloc[train_idx], y_train, X.iloc[test_idx])
        rows.append({"Model": name, **score(y_test, pred, prob)})
        matrices[name] = confusion_matrix(y_test, pred, labels=[0, 1])
        curves[name] = roc_curve(y_test, prob)
    return pd.DataFrame(rows), matrices, curves, (train_idx, test_idx)


def walk_forward_evaluation(features: dict, y: pd.Series, folds: int):
    """Expanding-window CV: each fold trains on the past and tests on what follows."""
    splitter = TimeSeriesSplit(n_splits=folds, gap=1)
    records = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(y), start=1):
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        for name, (model, feature_set) in build_all_models().items():
            X = features[feature_set]
            pred, prob = fit_predict(
                model, X.iloc[train_idx], y_train, X.iloc[test_idx]
            )
            records.append({"Model": name, "Fold": fold, **score(y_test, pred, prob)})
    per_fold = pd.DataFrame(records)
    summary = per_fold.groupby("Model", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    return per_fold, summary.reset_index()


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
def select_model(cv_summary: pd.DataFrame, holdout: pd.DataFrame) -> str:
    """Pick the model with the best mean walk-forward ROC AUC (baseline excluded).

    ROC AUC is used because it measures ranking skill independent of the 0.5
    threshold, and accuracy alone is misleading when one class is more common.
    """
    candidates = cv_summary[cv_summary["Model"] != BASELINE]
    best = candidates.sort_values("ROC AUC mean", ascending=False).iloc[0]
    base_cv = cv_summary.set_index("Model").loc[BASELINE]
    base_hold = holdout.set_index("Model").loc[BASELINE]
    best_hold = holdout.set_index("Model").loc[best["Model"]]

    auc_margin = best["ROC AUC mean"] - 0.5
    auc_consistent = best["ROC AUC mean"] - best["ROC AUC std"] > 0.5
    beats_baseline = best_hold["Accuracy"] > base_hold["Accuracy"]
    if auc_consistent and beats_baseline:
        verdict = (
            "Interpretation: the selected model ranks up/down days better than "
            "chance consistently across folds AND beats the always-up baseline on "
            "holdout accuracy, so there is a small but real predictive signal."
        )
    elif auc_consistent:
        verdict = (
            "Interpretation: mixed result. The model ranks up/down days slightly "
            "better than chance across folds (AUC), but it does not beat simply "
            "predicting 'up' every day on holdout accuracy. Any signal is too weak "
            "to be useful at the default 0.5 threshold."
        )
    else:
        verdict = (
            "Interpretation: the edge over chance is within fold-to-fold "
            "variation, so there is little evidence that any model predicts daily "
            "direction. This is consistent with daily gold returns being close to "
            "a random walk."
        )

    lines = [
        f"Selected model: {best['Model']}",
        "",
        "Selection rule: highest mean ROC AUC across walk-forward folds "
        "(baseline excluded).",
        "",
        "Walk-forward (mean +/- std across folds):",
    ]
    for _, row in cv_summary.iterrows():
        lines.append(
            f"  {row['Model']:<32} AUC {row['ROC AUC mean']:.3f} +/- "
            f"{row['ROC AUC std']:.3f}   "
            f"Acc {row['Accuracy mean']:.3f}   "
            f"BalAcc {row['Balanced Accuracy mean']:.3f}   "
            f"F1 {row['F1 mean']:.3f}"
        )
    lines += [
        "",
        f"Holdout accuracy: {best_hold['Accuracy']:.3f} "
        f"vs always-up baseline {base_hold['Accuracy']:.3f} "
        f"({best_hold['Accuracy'] - base_hold['Accuracy']:+.3f}).",
        f"Walk-forward accuracy vs baseline: "
        f"{best['Accuracy mean'] - base_cv['Accuracy mean']:+.3f}.",
        f"Walk-forward AUC is {auc_margin:+.3f} above chance (0.5).",
        "",
        verdict,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_metric_comparison(holdout: pd.DataFrame, output_path: Path) -> None:
    """Grouped bars: one group per metric, one colour per model."""
    metrics = ["Accuracy", "Balanced Accuracy", "F1", "ROC AUC"]
    models = holdout["Model"].tolist()
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (color, name) in enumerate(zip(COLORS, models)):
        values = holdout.set_index("Model").loc[name, metrics].to_numpy(float)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width * 0.92,
               color=color, label=name)
    ax.axhline(0.5, color="#1a1a1a", lw=1, ls="--")
    ax.text(1.0, 0.5, " chance", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8, color="#555555")
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (holdout period)")
    ax.set_title("Model comparison, holdout period")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3,
              frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(matrices: dict, output_path: Path) -> None:
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False)
    labels = ["Down", "Up"]
    for ax, (name, m) in zip(axes.ravel(), matrices.items()):
        # Row-normalised so each row shows what share of real Down/Up days
        # were predicted as each class; counts are printed underneath.
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{share[i, j]:.0%}\n({m[i, j]})",
                    ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.6 else "#1a1a1a",
                )
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name, fontsize=9)
    fig.suptitle("Confusion matrices, holdout period (row %, count)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(curves: dict, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1, ls="--", label="Chance")
    for color, (name, (fpr, tpr, _)) in zip(COLORS, curves.items()):
        if name == BASELINE:
            continue
        ax.plot(fpr, tpr, color=color, lw=2, label=name)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves, holdout period")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(data: pd.DataFrame, results_dir: Path, test_fraction=0.2, folds=5) -> str:
    data = data.sort_values("Date").reset_index(drop=True)
    engineered, raw = select_features(data)
    features = {"engineered": engineered, "raw": raw}
    y = data["Target"].astype(int)

    holdout, matrices, curves, (train_idx, test_idx) = holdout_evaluation(
        features, y, test_fraction
    )
    _, cv_summary = walk_forward_evaluation(features, y, folds)
    selection = select_model(cv_summary, holdout)

    results_dir.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(results_dir / "model_metrics.csv", index=False)
    cv_summary.to_csv(results_dir / "cv_metrics.csv", index=False)
    plot_metric_comparison(holdout, results_dir / "model_comparison.png")
    plot_confusion_matrices(matrices, results_dir / "confusion_matrices.png")
    plot_roc_curves(curves, results_dir / "roc_curves.png")

    dates = data["Date"]
    header = (
        f"Rows: {len(data)}  |  features: {engineered.shape[1]} engineered, "
        f"{raw.shape[1]} raw\n"
        f"Train: {dates.iloc[train_idx[0]].date()} to {dates.iloc[train_idx[-1]].date()}"
        f"  |  Test: {dates.iloc[test_idx[0]].date()} to {dates.iloc[test_idx[-1]].date()}\n"
        f"Share of Up days in test period: {y.iloc[test_idx].mean():.3f}\n"
    )
    report = header + "\n" + selection + "\n"
    (results_dir / "model_selection.txt").write_text(report)

    print("Holdout metrics:")
    print(holdout.round(3).to_string(index=False))
    print()
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate gold direction models.")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    args = parser.parse_args()

    from feature_engineering import Add_features

    data = Add_features(pd.read_csv(PROJECT_DIR / "Gold_Daily.csv"))
    run(data, args.results_dir, args.test_fraction, args.folds)
    print(f"Results saved to {args.results_dir}")


if __name__ == "__main__":
    main()
