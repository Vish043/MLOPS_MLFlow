"""
Run monitoring and drift simulation using the saved model and test data.
This script loads the model saved at models/best_model.joblib, loads the dataset,
preprocesses it the same way as training, evaluates baseline performance on test data,
then simulates drift and reports KS-test drift metrics and performance after drift.
"""
import joblib
import pandas as pd
from src.data_loader import load_data
from src.preprocessing import preprocess
from src.feature_engineering import add_derived_features, fit_encode_categoricals
from src.monitoring import simulate_drift, detect_drift
from sklearn.metrics import accuracy_score, roc_auc_score

MODEL_PATH = "models/best_model.joblib"


def main():
    print("Loading data...")
    df = load_data()
    df_fe = add_derived_features(df)
    X_train, X_test, y_train, y_test, preprocessors = preprocess(df_fe)

    # Encode categoricals if encoder was saved
    categorical_cols = preprocessors.get("categorical_cols", [])
    try:
        encoder = preprocessors.get("categorical_encoder")
    except Exception:
        encoder = None
    if categorical_cols:
        if encoder is not None:
            _, X_test_enc = fit_encode_categoricals(X_test, categorical_cols)
        else:
            # Fit encoder on X_train and transform X_test for monitoring purposes
            enc, X_train_enc = fit_encode_categoricals(X_train, categorical_cols)
            _, X_test_enc = fit_encode_categoricals(X_test, categorical_cols)
    else:
        X_test_enc = X_test

    print(f"Loading model from {MODEL_PATH}...")
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle.get("model")

    # Baseline performance
    try:
        y_proba = model.predict_proba(X_test_enc)[:, 1]
    except Exception:
        # If model expects specific columns order, align
        expected = model.feature_names_in_
        for col in expected:
            if col not in X_test_enc.columns:
                X_test_enc[col] = 0
        X_test_enc = X_test_enc[expected]
        y_proba = model.predict_proba(X_test_enc)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    print("Baseline metrics:")
    print("accuracy:", accuracy_score(y_test, y_pred))
    try:
        print("roc_auc:", roc_auc_score(y_test, y_proba))
    except Exception:
        print("roc_auc: N/A")

    # Simulate drift
    print("Simulating drift on test set...")
    X_drift = simulate_drift(X_test_enc, shift_fraction=0.3)

    # Detect drift
    drift_res = detect_drift(X_test_enc, X_drift, alpha=0.01)
    print("Drift detection summary:")
    print(drift_res)

    # Evaluate model on drifted data
    try:
        y_proba_d = model.predict_proba(X_drift)[:, 1]
    except Exception:
        # align columns
        expected = model.feature_names_in_
        for col in expected:
            if col not in X_drift.columns:
                X_drift[col] = 0
        X_drift = X_drift[expected]
        y_proba_d = model.predict_proba(X_drift)[:, 1]
    y_pred_d = (y_proba_d >= 0.5).astype(int)
    print("Post-drift metrics:")
    print("accuracy:", accuracy_score(y_test, y_pred_d))
    try:
        print("roc_auc:", roc_auc_score(y_test, y_proba_d))
    except Exception:
        print("roc_auc: N/A")

    if drift_res.get("is_drift"):
        print("Drift detected — consider retraining or alerting.")
    else:
        print("No significant drift detected.")


if __name__ == '__main__':
    main()
