import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from models import fit_models, train_and_evaluate_models
from plot_model_comparison import plot_confusion_matrices, plot_model_comparison


class ModelTrainingTests(unittest.TestCase):
    def test_fit_models_returns_estimators_that_predict(self):
        features, labels = make_classification(
            n_samples=120,
            n_features=6,
            n_informative=4,
            random_state=7,
        )

        models = fit_models(pd.DataFrame(features), pd.Series(labels))

        self.assertEqual(
            set(models),
            {"Logistic Regression", "Logistic Regression + PCA", "XGBoost"},
        )
        for model in models.values():
            self.assertEqual(model.predict(features[:5]).shape, (5,))
            self.assertEqual(model.predict_proba(features[:5]).shape, (5, 2))

    def test_train_and_evaluate_models_uses_numeric_features_and_returns_metrics(self):
        features, labels = make_classification(
            n_samples=120,
            n_features=6,
            n_informative=4,
            random_state=12,
        )
        data = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(6)])
        data["Date"] = pd.date_range("2020-01-01", periods=len(data))
        data["Target"] = labels

        metrics, confusion_matrices = train_and_evaluate_models(data)

        self.assertEqual(len(metrics), 3)
        self.assertEqual(
            set(metrics.columns),
            {"Model", "Accuracy", "Precision", "Recall", "F1"},
        )
        self.assertTrue(metrics.iloc[:, 1:].apply(
            lambda column: column.between(0, 1).all()
        ).all())
        self.assertEqual(
            set(confusion_matrices),
            {"Logistic Regression", "Logistic Regression + PCA", "XGBoost"},
        )
        for matrix in confusion_matrices.values():
            self.assertEqual(matrix.shape, (2, 2))
            self.assertEqual(matrix.sum(), 24)


class ModelComparisonPlotTests(unittest.TestCase):
    def test_plot_model_comparison_saves_chart_from_precomputed_metrics(self):
        metrics = pd.DataFrame(
            {
                "Model": ["Logistic Regression", "XGBoost"],
                "Accuracy": [0.61, 0.63],
                "Macro F1": [0.59, 0.62],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "comparison.png"
            plot_model_comparison(metrics, output_path)

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_plot_confusion_matrices_saves_chart_for_all_models(self):
        matrices = {
            "Logistic Regression": np.array([[10, 2], [3, 9]]),
            "XGBoost": np.array([[9, 3], [4, 8]]),
        }

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "confusion_matrices.png"
            plot_confusion_matrices(matrices, output_path)

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_plot_confusion_matrices_rejects_malformed_matrix(self):
        with self.assertRaisesRegex(ValueError, "shape \\(2, 2\\)"):
            plot_confusion_matrices(
                {"Logistic Regression": np.array([[1, 2, 3]])},
                Path("unused.png"),
            )

    def test_plot_model_comparison_rejects_scores_outside_zero_to_one(self):
        metrics = pd.DataFrame({"Model": ["XGBoost"], "Accuracy": [1.1]})

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            plot_model_comparison(metrics, Path("unused.png"))

    def test_plot_model_comparison_rejects_missing_model_column(self):
        metrics = pd.DataFrame({"Accuracy": [0.63]})

        with self.assertRaisesRegex(ValueError, "'Model' column"):
            plot_model_comparison(metrics, Path("unused.png"))


if __name__ == "__main__":
    unittest.main()
