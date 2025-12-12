"""
Evaluation helpers: compute and print metrics, feature importance visualization.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def print_metrics(metrics_dict):
    for model_name, metrics in metrics_dict.items():
        print(f"=== {model_name} ===")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        print()


def plot_feature_importance(rf_model, feature_names, show=True, save_path=None):
    if not hasattr(rf_model, "feature_importances_"):
        print("Model has no feature_importances_")
        return
    imp = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=imp.values[:20], y=imp.index[:20])
    plt.title("Feature importances")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
