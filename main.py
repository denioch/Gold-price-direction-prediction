from pathlib import Path

import pandas as pd

from feature_engineering import Add_features
from models import train_and_evaluate_models
from plot_model_comparison import plot_confusion_matrices, plot_model_comparison


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


def main():
    gold_data = pd.read_csv(PROJECT_DIR / "Gold_Daily.csv")
    featured_data = Add_features(gold_data)
    metrics, confusion_matrices = train_and_evaluate_models(featured_data)

    metrics_path = RESULTS_DIR / "model_metrics.csv"
    plot_path = RESULTS_DIR / "model_comparison.png"
    confusion_path = RESULTS_DIR / "confusion_matrices.png"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    plot_model_comparison(metrics, plot_path)
    plot_confusion_matrices(confusion_matrices, confusion_path)

    print(metrics.to_string(index=False))
    print(f"\nMetrics saved to {metrics_path}")
    print(f"Comparison plot saved to {plot_path}")
    print(f"Confusion matrices saved to {confusion_path}")


if __name__ == "__main__":
    main()
