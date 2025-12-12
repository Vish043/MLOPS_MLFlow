"""
Preprocessing utilities: missing handling, scaling, train/test split.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def preprocess(df, target_col="target", test_size=0.2, random_state=42):
    """Cleans dataframe, imputes missing values, scales numeric features and returns split sets.
    Returns: X_train, X_test, y_train, y_test, preprocessors dict
    """
    df = df.copy()
    # Drop rows where target is missing
    df = df[df[target_col].notna()]

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    # Identify numeric and categorical columns (simple heuristic)
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # Impute numeric with median
    num_imputer = SimpleImputer(strategy="median")
    X_num = pd.DataFrame(num_imputer.fit_transform(X[numeric_cols]), columns=numeric_cols)

    # For categorical, impute most frequent
    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_cat = pd.DataFrame(cat_imputer.fit_transform(X[categorical_cols]), columns=categorical_cols)
    else:
        X_cat = pd.DataFrame(index=X.index)
        cat_imputer = None

    # Scale numeric
    scaler = StandardScaler()
    X_num_scaled = pd.DataFrame(scaler.fit_transform(X_num), columns=numeric_cols)

    # Recombine
    X_processed = pd.concat([X_num_scaled.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessors = {"num_imputer": num_imputer, "cat_imputer": cat_imputer, "scaler": scaler, "numeric_cols": numeric_cols, "categorical_cols": categorical_cols}

    return X_train, X_test, y_train, y_test, preprocessors
