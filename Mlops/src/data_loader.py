"""
Data loading utilities for the UCI Heart Disease (Cleveland) dataset.
The dataset is fetched from the UCI ML repository (processed.cleveland.data).
"""
import os
import pandas as pd
import requests
from io import StringIO

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
)

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def download_data(save_path="data/heart.csv"):
    """Download dataset and save to disk (data/heart.csv).
    Returns path to saved file.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Downloading data from {DATA_URL}...")
    r = requests.get(DATA_URL)
    r.raise_for_status()
    # The UCI file uses '?' for missing values; keep as-is for parser to handle
    raw = r.text
    df = pd.read_csv(StringIO(raw), header=None, names=COLUMN_NAMES)
    df.to_csv(save_path, index=False)
    print(f"Saved dataset to {save_path}")
    return save_path


def load_data(path="data/heart.csv", download_if_missing=True):
    """Load data into a pandas DataFrame. If file missing and download_if_missing,
    download from UCI.
    """
    if not os.path.exists(path):
        if download_if_missing:
            download_data(path)
        else:
            raise FileNotFoundError(path)
    df = pd.read_csv(path)
    # Replace ? with NaN
    df = df.replace("?", pd.NA)
    # convert numeric columns that may be strings (ca, thal)
    for col in ["ca", "thal"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Target: turn >0 into 1 (presence)
    if "target" in df.columns:
        df["target"] = df["target"].apply(lambda x: 1 if (pd.notna(x) and float(x) > 0) else 0)
    return df
