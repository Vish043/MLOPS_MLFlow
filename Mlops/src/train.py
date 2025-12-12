"""
Training pipeline: trains Logistic Regression and Random Forest, evaluates, saves best model.
Optional MLflow logging if mlflow is installed.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except Exception:
    MLFLOW_AVAILABLE = False


def train_and_select(X_train, y_train, X_val, y_val, preprocessors, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)

    results = {}

    # Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_val)
    y_proba = lr.predict_proba(X_val)[:, 1]
    results["logistic_regression"] = _score_dict(y_val, y_pred, y_proba)

    # Model 2: Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_val)
    y_proba = rf.predict_proba(X_val)[:, 1]
    results["random_forest"] = _score_dict(y_val, y_pred, y_proba)

    # Choose best by roc_auc
    best_name = max(results.keys(), key=lambda k: results[k]["roc_auc"])
    best_model = rf if best_name == "random_forest" else lr

    # Save model and preprocessors
    model_path = os.path.join(models_dir, "best_model.joblib")
    joblib.dump({"model": best_model, "preprocessors": preprocessors}, model_path)

    # Optional MLflow logging
    if MLFLOW_AVAILABLE:
        with mlflow.start_run():
            mlflow.log_param("best_model", best_name)
            for name, metrics in results.items():
                mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})
            mlflow.log_artifact(model_path)

    return best_name, results, model_path


def _score_dict(y_true, y_pred, y_proba):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }
