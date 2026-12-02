# Gold price direction prediction

## Run the full pipeline

Install the dependencies and run the pipeline from the repository root:

```bash
python -m pip install -r requirements.txt
python main.py
```

These commands use the Python interpreter selected in your terminal. In VS
Code, choose your system Python with **Python: Select Interpreter** if you
don't want to use a virtual environment. Check the active interpreter with
`python -c "import sys; print(sys.executable)"`.

`main.py` runs feature engineering, trains and evaluates Logistic Regression,
Logistic Regression with PCA, and XGBoost using a chronological 80/20
train/test split, then saves the metrics and comparison chart in `results/`.
It also saves side-by-side confusion matrices for the same held-out test data
as `results/confusion_matrices.png`.
Feature engineering downloads S&P 500 data from Yahoo Finance, so an internet
connection is required.
The XGBoost `scale_pos_weight=2` setting ranked best for F1 in a limited
three-fold chronological search on the current dataset; it is not guaranteed
to be globally optimal.

To run only the model and plotting tests:

```bash
python -m unittest discover -s tests
```

`plot_model_comparison.py` can also be run separately with a precomputed
metrics CSV:

```bash
python plot_model_comparison.py --metrics results/model_metrics.csv
```
