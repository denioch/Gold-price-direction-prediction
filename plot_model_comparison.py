import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def plot_confusion_matrices(confusion_matrices: dict, output_path: Path) -> None:
    """Plot count-based confusion matrices for models evaluated on the same holdout."""
    if not confusion_matrices:
        raise ValueError("At least one confusion matrix is required.")

    matrices = {}
    for model, values in confusion_matrices.items():
        matrix = np.asarray(values)
        if matrix.shape != (2, 2):
            raise ValueError(f"Confusion matrix for {model!r} must have shape (2, 2).")
        if (
            not np.issubdtype(matrix.dtype, np.number)
            or not np.isfinite(matrix).all()
            or (matrix < 0).any()
            or not np.equal(matrix, np.floor(matrix)).all()
        ):
            raise ValueError(f"Confusion matrix for {model!r} must contain non-negative counts.")
        matrices[model] = matrix

    max_count = max(matrix.max() for matrix in matrices.values())
    figure, axes = plt.subplots(
        1,
        len(matrices),
        figsize=(5 * len(matrices), 4.5),
        squeeze=False,
        constrained_layout=True,
    )
    labels = ["Down (0)", "Up (1)"]
    image = None

    for axis, (model, matrix) in zip(axes.ravel(), matrices.items()):
        image = axis.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=max_count if max_count > 0 else 1,
        )
        axis.set(
            xticks=range(2),
            xticklabels=labels,
            yticks=range(2),
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="Actual",
            title=model,
        )
        axis.set_xticklabels(labels, rotation=20, ha="right")

        for row in range(2):
            for column in range(2):
                count = int(matrix[row, column])
                text_color = "white" if count > max_count / 2 else "black"
                axis.text(
                    column,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    color=text_color,
                )

    figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Number of predictions",
        fraction=0.025,
        pad=0.04,
    )
    figure.suptitle("Confusion matrices (held-out test set)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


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
