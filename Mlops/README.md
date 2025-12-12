# MLOps for Heart Disease Prediction

This project demonstrates an end-to-end MLOps workflow for predicting heart disease.

Contents:
- data/: dataset files (downloaded by scripts)
- notebooks/: exploratory notebook
- models/: saved models
- src/: source code (data loading, preprocessing, feature engineering, training, evaluation, monitoring)
- app.py: Flask REST API for prediction
- run_train.py: convenience script to run full training and save best model

Quick start

1. Create a virtual environment and activate it.

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Run training (this will download the dataset automatically):

```powershell
python run_train.py
```

4. Start the API server:

```powershell
python app.py
```

Then POST JSON to `http://127.0.0.1:5000/predict` with the patient features to get a prediction.

Notes
- The project uses the UCI Heart Disease (Cleveland) processed dataset.
- Monitoring includes a simple drift simulation using KS tests and example retraining flow.

Files of interest
- `src/data_loader.py` - downloads and loads the dataset
- `src/preprocessing.py` - cleaning and scaling
- `src/feature_engineering.py` - derived features & encoders
- `src/train.py` - training logic and MLflow optional logging
- `src/evaluate.py` - metrics and model selection
- `src/monitoring.py` - drift detection and retraining hooks
- `app.py` - Flask API for serving saved model

License: MIT
