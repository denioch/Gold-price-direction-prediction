import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    price = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    data = pd.DataFrame(
        {
            "Date": pd.bdate_range("2010-01-01", periods=n),
            "Price": price,
            "Open": price * 0.999,
            "High": price * 1.01,
            "Low": price * 0.99,
            "Change %": rng.normal(0, 0.01, n),
            "feature_a": rng.normal(size=n),
            "feature_b": rng.normal(size=n),
        }
    )
    data["Target"] = (np.roll(price, -1) > price).astype(int)
    return data.iloc[:-1]


class EvaluateTests(unittest.TestCase):
    def test_feature_selection_excludes_target_date_and_change(self):
        engineered, raw = evaluate.select_features(make_data())
        for column in ("Target", "Date", "Change %"):
            self.assertNotIn(column, engineered.columns)
        self.assertEqual(list(raw.columns), evaluate.RAW_FEATURES)

    def test_holdout_split_is_chronological_with_gap(self):
        data = make_data()
        engineered, raw = evaluate.select_features(data)
        _, _, _, (train_idx, test_idx) = evaluate.holdout_evaluation(
            {"engineered": engineered, "raw": raw}, data["Target"], 0.2
        )
        self.assertLess(train_idx.max() + 1, test_idx.min())

    def test_run_writes_all_outputs_and_metrics_are_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluate.run(make_data(), out, folds=3)
            for name in (
                "model_metrics.csv",
                "cv_metrics.csv",
                "model_comparison.png",
                "confusion_matrices.png",
                "roc_curves.png",
                "model_selection.txt",
            ):
                self.assertTrue((out / name).exists(), name)
            metrics = pd.read_csv(out / "model_metrics.csv")
            self.assertEqual(len(metrics), 5)
            scores = metrics.drop(columns="Model")
            self.assertTrue(((scores >= 0) & (scores <= 1)).all().all())
            baseline = metrics.set_index("Model").loc[evaluate.BASELINE]
            self.assertEqual(baseline["Recall"], 1.0)
            self.assertIn("Selected model:", (out / "model_selection.txt").read_text())


if __name__ == "__main__":
    unittest.main()
