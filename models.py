from sklearn.decomposition import PCA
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
