"""
Simple feature engineering: derive useful features and encoders.
"""
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def add_derived_features(df):
    """Add simple derived features such as age buckets and chol-to-trestbps ratio.
    Operates on a pandas DataFrame and returns a new DataFrame.
    """
    df = df.copy()
    # Age buckets
    df["age_bucket"] = pd.cut(df["age"], bins=[0, 40, 55, 70, 120], labels=["young", "middle", "senior", "elder"])
    # cholesterol / resting bp ratio
    df["chol_bp_ratio"] = df["chol"] / (df["trestbps"] + 1e-6)
    return df


def fit_encode_categoricals(df, categorical_cols):
    """Fit OneHotEncoder on given categorical columns and return encoder and transformed df.
    Returns: encoder, transformed_df
    """
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if len(categorical_cols) == 0:
        return enc, df
    cat_vals = enc.fit_transform(df[categorical_cols].astype(str))
    cat_cols = enc.get_feature_names_out(categorical_cols)
    df_cat = pd.DataFrame(cat_vals, columns=cat_cols, index=df.index)
    df_rest = df.drop(columns=categorical_cols)
    df_final = pd.concat([df_rest, df_cat], axis=1)
    return enc, df_final
