from pathlib import Path

import pandas as pd

from evaluate import run as run_evaluation
from feature_engineering import Add_features


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


def main():
    gold_data = pd.read_csv(PROJECT_DIR / "Gold_Daily.csv")
    featured_data = Add_features(gold_data)
    run_evaluation(featured_data, RESULTS_DIR)
    print(f"Results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
