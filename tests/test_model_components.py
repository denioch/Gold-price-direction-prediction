import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from evaluate import run as run_evaluation, select_features
from models import fit_models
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

    def test_select_features_rejects_non_binary_target(self):
        data = pd.DataFrame(
            {
                "Date": ["2020-01-01"],
                "Price": [1.0],
                "Open": [1.0],
                "High": [1.0],
                "Low": [1.0],
                "Target": [1.5],
            }
        )

        with self.assertRaisesRegex(ValueError, "binary"):
            select_features(data)

    def test_evaluation_run_saves_holdout_cv_and_plot_outputs(self):
        features, labels = make_classification(
            n_samples=150,
            n_features=6,
            n_informative=4,
            random_state=12,
        )
        data = pd.DataFrame(
            features,
            columns=["Price", "Open", "High", "Low", "feature_4", "feature_5"],
        )
        data["Date"] = pd.date_range("2020-01-01", periods=len(data))
        data["Target"] = labels

        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory)
            run_evaluation(data, results_dir, folds=2)

            holdout = pd.read_csv(results_dir / "model_metrics.csv")
            cv_summary = pd.read_csv(results_dir / "cv_metrics.csv")
            self.assertEqual(len(holdout), 5)
            self.assertIn("Balanced Accuracy", holdout.columns)
            self.assertIn("ROC AUC", holdout.columns)
            self.assertEqual(set(holdout["Model"]), set(cv_summary["Model"]))
            for output_name in (
                "model_comparison.png",
                "confusion_matrices.png",
                "roc_curves.png",
                "model_selection.txt",
            ):
                output_path = results_dir / output_name
                self.assertTrue(output_path.is_file())
                self.assertGreater(output_path.stat().st_size, 0)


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
