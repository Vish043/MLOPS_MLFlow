"""
Simple Flask API to serve the saved model.
POST /predict expects JSON with the patient features (same columns as training except target).
Returns: {"has_disease": "yes"/"no", "probability": float}
"""
from flask import Flask, request, jsonify, render_template
import joblib
import traceback
import pandas as pd
from src.feature_engineering import add_derived_features, fit_encode_categoricals

MODEL_PATH = "models/best_model.joblib"

app = Flask(__name__)

model_bundle = None


def load_model():
    global model_bundle
    model_bundle = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")


@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")

@app.route("/predict_form", methods=["GET"])
def predict_form():
    return render_template("predict_form.html")

@app.route("/api", methods=["GET"])
def api_docs():
    return jsonify({
        "message": "Heart Disease Prediction API",
        "endpoints": {
            "GET /": "Home page with HTML interface",
            "GET /predict_form": "Prediction form interface",
            "POST /predict": {
                "description": "Make a prediction",
                "parameters": "JSON with patient features (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)",
                "returns": {"has_disease": "yes/no", "probability": "float"}
            },
            "GET /api": "This API documentation"
        }
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model_bundle is None:
            load_model()
        payload = request.get_json()
        print("Received payload:", payload)
        # Expect a single record or list
        if isinstance(payload, dict):
            df = pd.DataFrame([payload])
        else:
            df = pd.DataFrame(payload)
        print("Created DataFrame:", df.columns.tolist())

        # Convert all columns to numeric first to handle string inputs from form
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Load model and preprocessors
        model = model_bundle.get("model")
        preprocessors = model_bundle.get("preprocessors")
        numeric_cols = preprocessors.get("numeric_cols", [])
        categorical_cols = preprocessors.get("categorical_cols", [])

        # Add any derived features
        df = add_derived_features(df)

        # Coerce numeric columns again after feature engineering
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            else:
                df[col] = 0

        # Fill NA values appropriately for each column type
        for col in df.columns:
            if df[col].dtype.name == 'category':
                # For categorical columns, fill with the most frequent value or a default
                if df[col].isna().any():
                    mode_val = df[col].mode()
                    if not mode_val.empty:
                        df[col] = df[col].fillna(mode_val[0])
                    else:
                        # If no mode, use the first category or convert to string
                        df[col] = df[col].astype(str).fillna('0')
            else:
                # For numeric columns, fill with 0
                df[col] = df[col].fillna(0)

        # Handle categorical encoding if needed
        if categorical_cols and preprocessors.get("categorical_encoder"):
            _, X = fit_encode_categoricals(df, categorical_cols)
            # Ensure we have all the columns the model expects
            expected_cols = model_bundle["model"].feature_names_in_
            missing_cols = set(expected_cols) - set(X.columns)
            for col in missing_cols:
                X[col] = 0
            X = X[expected_cols]  # Ensure correct column order
        else:
            X = df[numeric_cols]
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        resp = []
        for p, pr in zip(pred, proba):
            resp.append({"has_disease": "yes" if p == 1 else "no", "probability": float(pr)})
        return jsonify(resp[0] if len(resp) == 1 else resp)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"failed to predict: {str(e)}"}), 500


if __name__ == '__main__':
    try:
        load_model()
    except Exception as e:
        print("Model not loaded at startup; call /predict after training and saving model.", e)
    app.run(debug=True)
