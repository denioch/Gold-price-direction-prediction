# Gold price direction prediction

## Model training

`models.py` provides Logistic Regression, Logistic Regression with PCA, and
XGBoost. Pass the training split into the models:

```python
from models import fit_models

models = fit_models(X_train, y_train)
predictions = {name: model.predict(X_test) for name, model in models.items()}
probabilities = {
    name: model.predict_proba(X_test)[:, 1]
    for name, model in models.items()
}
```

`plot_model_comparison.py` plots metrics produced by the evaluation code; it
does not calculate evaluation scores. The CSV should have a `Model` column and
one or more numeric metric columns with values from 0 to 1:

```bash
python plot_model_comparison.py --metrics results/model_metrics.csv
```

Install Python dependencies with `python -m pip install -r requirements.txt`.
On macOS, XGBoost also requires the OpenMP runtime (`brew install libomp`).

Run the model and plotting tests with:

```bash
python -m unittest discover -s tests
```
