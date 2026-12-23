from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric dtypes to reduce RAM footprint by ~40-50%."""
    out = df.copy()
    for col in out.columns:
        col_type = out[col].dtype
        if pd.api.types.is_float_dtype(col_type):
            out[col] = out[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(col_type):
            c_min, c_max = out[col].min(), out[col].max()
            if c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                out[col] = out[col].astype(np.int16)
            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                out[col] = out[col].astype(np.int32)
    return out


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create safe, vectorized domain features when relevant columns exist.
    Uses dynamic checks so it works across Playground Series schema variants.
    """
    out = df.copy()

    # Example 1: Curvature x Speed interaction (centrifugal crash risk proxy)
    if {"curvature", "speed_limit"}.issubset(out.columns):
        out["curvature_speed_risk"] = (
            out["curvature"].astype(np.float32) * (out["speed_limit"].astype(np.float32) ** 2)
        )

    # Example 2: Historical accidents per lane (if both columns exist)
    if {"num_reported_accidents", "num_lanes"}.issubset(out.columns):
        denom = out["num_lanes"].astype(np.float32).clip(lower=1.0)
        out["accidents_per_lane"] = out["num_reported_accidents"].astype(np.float32) / denom

    return out


@dataclass
class TabularPreprocessor:
    """
    Leakage-free preprocessor matching the paper:
    - Numeric missing -> train median
    - Categorical missing -> 'Unknown'
    """
    num_cols: List[str] = field(default_factory=list)
    cat_cols: List[str] = field(default_factory=list)
    medians_: Dict[str, float] = field(default_factory=dict)

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        self.cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        self.medians_ = {
            c: float(X[c].median()) if pd.notna(X[c].median()) else 0.0
            for c in self.num_cols
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.num_cols:
            if c in out.columns:
                out[c] = out[c].fillna(self.medians_[c]).astype(np.float32)
        for c in self.cat_cols:
            if c in out.columns:
                out[c] = out[c].astype(str).replace({"nan": "Unknown", "None": "Unknown"}).fillna("Unknown")
        return optimize_memory(out)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def load_and_prepare_data(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    target_col: str = "accident_risk",
    id_col: str = "id",
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series | None, TabularPreprocessor]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    test_ids = test_df[id_col] if id_col in test_df.columns else None

    y = train_df[target_col].astype(np.float32)
    X_train_raw = train_df.drop(columns=[c for c in (id_col, target_col) if c in train_df.columns])
    X_test_raw = test_df.drop(columns=[c for c in (id_col,) if c in test_df.columns])

    # Apply vectorized domain feature engineering
    X_train_fe = add_domain_features(X_train_raw)
    X_test_fe = add_domain_features(X_test_raw)

    # Fit ONLY on train to prevent data leakage
    prep = TabularPreprocessor()
    X_train = prep.fit_transform(X_train_fe)
    X_test = prep.transform(X_test_fe)

    return X_train, y, X_test, test_ids, prep


if __name__ == "__main__":
    X_tr, y_tr, X_te, _, prep = load_and_prepare_data()
    print(f"Prepared Train: {X_tr.shape} | Test: {X_te.shape}")
    print(f"Categorical cols: {prep.cat_cols}")
    print(f"Numeric cols:     {prep.num_cols}")