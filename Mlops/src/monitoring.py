"""
Monitoring and drift detection utilities.
- Simulate drift by shifting numeric features
- Use KS test to detect distribution changes
- If drift detected, log and optionally call retraining hook
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import joblib
import os


def simulate_drift(X, shift_fraction=0.2, random_state=42):
    """Return a new DataFrame with small shifts applied to numeric columns.
    shift_fraction is fraction of std to shift by.
    """
    rng = np.random.default_rng(random_state)
    X_d = X.copy()
    numeric_cols = X_d.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        shift = rng.normal(loc=0.0, scale=shift_fraction * X_d[col].std())
        X_d[col] = X_d[col] + shift
    return X_d


def detect_drift(X_ref, X_new, alpha=0.01):
    """Run KS test for each numeric column. Return dict of column -> p-value and a boolean drift flag.
    Columns with p-value < alpha are flagged as drifted.
    """
    results = {}
    drifted = []
    numeric_cols = X_ref.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        stat, p = ks_2samp(X_ref[col], X_new[col])
        results[col] = {"stat": float(stat), "p_value": float(p)}
        if p < alpha:
            drifted.append(col)
    return {"per_feature": results, "drifted_features": drifted, "is_drift": len(drifted) > 0}


def retrain_if_drift(model_path, X_train, y_train, X_val, y_val):
    """Simple retrain routine: re-run training if model file exists. This function is a placeholder
    that demonstrates where you'd call the training logic.
    """
    if os.path.exists(model_path):
        print(f"Drift detected — retraining using existing training data and saving to {model_path}")
        # Very simple re-train: load current model object (skipped) and replace
        # For a real pipeline, call train.train_and_select() with updated data
        # Placeholder: just save a stub
        joblib.dump({"note": "retrained placeholder"}, model_path)
        return True
    else:
        print("No existing model found to retrain")
        return False
