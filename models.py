import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42),
        ),
        "Logistic Regression + PCA": make_pipeline(
            StandardScaler(),
            PCA(n_components=0.95),
            LogisticRegression(max_iter=2000, random_state=42),
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=2,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def fit_models(X_train, y_train):
    """Fit the requested classifiers using an already prepared training split."""
    models = build_models()
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def train_and_evaluate_models(data, test_fraction=0.2):
    """Train on earlier rows and evaluate on the final chronological holdout."""
    if "Target" not in data.columns:
        raise ValueError("Input data must include a 'Target' column.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    features = data.drop(columns="Target").select_dtypes(include="number")
    if features.empty:
        raise ValueError("Input data must include at least one numeric feature.")
    if features.isna().any().any():
        raise ValueError("Numeric features must not contain missing values.")

    split_index = int(len(data) * (1 - test_fraction))
    if split_index == 0 or split_index == len(data):
        raise ValueError("Input data must have enough rows for training and testing.")

    labels = data["Target"]
    models = fit_models(features.iloc[:split_index], labels.iloc[:split_index])
    X_test = features.iloc[split_index:]
    y_test = labels.iloc[split_index:]

    rows = []
    confusion_matrices = {}
    for name, model in models.items():
        predictions = model.predict(X_test)
        confusion_matrices[name] = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1": f1_score(y_test, predictions, zero_division=0),
            }
        )

    return pd.DataFrame(rows), confusion_matrices
