import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_model_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot precomputed model metrics without calculating evaluation scores."""
    if "Model" not in metrics.columns:
        raise ValueError("Metrics must include a 'Model' column.")

    score_columns = [
        column
        for column in metrics.select_dtypes(include="number").columns
        if column != "Model"
    ]
    if not score_columns:
        raise ValueError("Metrics must include at least one numeric score column.")

    scores = metrics.set_index("Model")[score_columns]
    if scores.empty or scores.isna().any().any():
        raise ValueError("Metrics must contain at least one model and no missing scores.")
    if ((scores < 0) | (scores > 1)).any().any():
        raise ValueError("All plotted scores must be between 0 and 1.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    axis = scores.plot(
        kind="bar",
        figsize=(10, 6),
        ylim=(0, 1),
        ylabel="Score",
        title="Model comparison",
        rot=0,
        grid=True,
    )
    axis.legend(loc="lower right")
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def main():
    parser = argparse.ArgumentParser(
        description="Plot precomputed evaluation metrics for model comparison."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        required=True,
        help="CSV with a Model column and numeric metric columns from evaluation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/model_comparison.png"),
        help="Path for the comparison plot.",
    )
    args = parser.parse_args()
    plot_model_comparison(pd.read_csv(args.metrics), args.output)
    print(f"Model comparison plot saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
