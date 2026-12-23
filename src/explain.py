from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

from .preprocess import load_and_prepare_data

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_global_shap_plot(sample_size: int = 1000) -> None:
    """Save a global SHAP beeswarm summary plot from the trained CatBoost model."""
    X, _, _, _, _ = load_and_prepare_data()
    model = CatBoostRegressor()
    model.load_model(str(MODEL_DIR / "catboost_model.cbm"))

    sample_X = X.sample(min(sample_size, len(X)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample_X)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, sample_X, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=150)
    plt.close()
    print(f"Saved global SHAP summary to {OUTPUT_DIR / 'shap_summary.png'}")


def explain_single_prediction(model: CatBoostRegressor, row_df: pd.DataFrame, top_k: int = 3) -> dict:
    """Return top_k positive/negative SHAP drivers for a single road input."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer(row_df)

    values = shap_vals.values[0]
    base_value = float(shap_vals.base_values[0])
    features = row_df.columns.tolist()

    contributions = sorted(
        [
            {"feature": f, "value": str(row_df[f].iloc[0]), "impact": round(float(v), 5)}
            for f, v in zip(features, values)
        ],
        key=lambda x: abs(x["impact"]),
        reverse=True,
    )

    return {
        "base_risk": round(base_value, 4),
        "top_factors": contributions[:top_k],
        "all_factors": contributions,
    }


if __name__ == "__main__":
    generate_global_shap_plot()