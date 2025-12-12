"""
Convenience script to run full preprocessing, training and save best model.
"""
from src.data_loader import load_data
from src.preprocessing import preprocess
from src.feature_engineering import add_derived_features, fit_encode_categoricals
from src.train import train_and_select
from src.evaluate import print_metrics


def main():
    df = load_data()
    # Feature engineering first
    df_fe = add_derived_features(df)
    
    # Preprocess (impute, scale, split)
    # Note: at this point df_fe has the derived categorical columns like age_bucket
    X_train, X_test, y_train, y_test, preprocessors = preprocess(df_fe)
    
    # Now encode any categorical columns (including our derived ones)
    categorical_cols = preprocessors['categorical_cols']
    encoder, X_train = fit_encode_categoricals(X_train, categorical_cols)
    _, X_test = fit_encode_categoricals(X_test, categorical_cols)
    # Add encoder to preprocessors for later use
    preprocessors['categorical_encoder'] = encoder

    # Train and select best model
    best_name, results, model_path = train_and_select(X_train, y_train, X_test, y_test, preprocessors)

    print(f"Best model: {best_name}")
    print_metrics(results)
    print(f"Saved best model to {model_path}")

if __name__ == '__main__':
    main()
