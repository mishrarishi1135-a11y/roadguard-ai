from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error, r2_score
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

from .preprocess import load_and_prepare_data

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def prepare_for_boosting_libs(X_tr: pd.DataFrame, X_va: pd.DataFrame, cat_cols: list[str]):
    """Convert object columns to pandas 'category' dtype for fast LightGBM/XGBoost handling."""
    X_tr_c = X_tr.copy()
    X_va_c = X_va.copy()
    for col in cat_cols:
        cats = pd.Categorical(X_tr_c[col]).categories
        X_tr_c[col] = pd.Categorical(X_tr_c[col], categories=cats)
        X_va_c[col] = pd.Categorical(X_va_c[col], categories=cats)
    return X_tr_c, X_va_c


def train_ensemble(n_splits: int = 5, random_state: int = 42) -> None:
    t0 = time.time()
    X, y, X_test, test_ids, prep = load_and_prepare_data()
    cat_cols = prep.cat_cols

    print(f"Loaded data -> X: {X.shape}, y: {y.shape}, X_test: {X_test.shape}")
    print(f"Categorical cols ({len(cat_cols)}): {cat_cols}\n")

    # Preprocessor save karein (FastAPI inference ke liye)
    joblib.dump(prep, MODEL_DIR / "preprocessor.joblib")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_cb = np.zeros(len(X), dtype=np.float32)
    oof_lgb = np.zeros(len(X), dtype=np.float32)
    oof_xgb = np.zeros(len(X), dtype=np.float32)

    test_cb = np.zeros(len(X_test), dtype=np.float32)
    test_lgb = np.zeros(len(X_test), dtype=np.float32)
    test_xgb = np.zeros(len(X_test), dtype=np.float32)

    # Full test copy with category dtypes for LGBM/XGB
    X_test_cat = X_test.copy()
    for col in cat_cols:
        X_test_cat[col] = X_test_cat[col].astype("category")

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        print(f"========== FOLD {fold}/{n_splits} ==========")
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        # --- 1. CatBoost Regressor ---
        cb_model = CatBoostRegressor(
            iterations=2000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            eval_metric="RMSE",
            cat_features=cat_cols,
            l2_leaf_reg=3.0,
            random_seed=random_state + fold,
            verbose=0,
        )
        cb_model.fit(
            X_tr, y_tr,
            eval_set=(X_va, y_va),
            early_stopping_rounds=100,
            use_best_model=True,
        )
        oof_cb[val_idx] = cb_model.predict(X_va)
        test_cb += cb_model.predict(X_test) / n_splits

        # --- 2. LightGBM Regressor ---
        X_tr_c, X_va_c = prepare_for_boosting_libs(X_tr, X_va, cat_cols)
        lgb_model = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state + fold,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_model.fit(
            X_tr_c, y_tr,
            eval_x=X_va_c,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof_lgb[val_idx] = lgb_model.predict(X_va_c)
        test_lgb += lgb_model.predict(X_test_cat) / n_splits

        # --- 3. XGBoost Regressor ---
        xgb_model = xgb.XGBRegressor(
            n_estimators=2000,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=100,
            eval_metric="rmse",
            random_state=random_state + fold,
            n_jobs=-1,
        )
        xgb_model.fit(
            X_tr_c, y_tr,
            eval_set=[(X_va_c, y_va)],
            verbose=False,
        )
        oof_xgb[val_idx] = xgb_model.predict(X_va_c)
        test_xgb += xgb_model.predict(X_test_cat) / n_splits

        # Save last fold models for fast API & SHAP inference
        if fold == n_splits:
            cb_model.save_model(str(MODEL_DIR / "catboost_model.cbm"))
            joblib.dump(lgb_model, MODEL_DIR / "lgbm_model.pkl")
            joblib.dump(xgb_model, MODEL_DIR / "xgb_model.pkl")

        print(
            f"Fold {fold} RMSE -> "
            f"CatBoost: {root_mean_squared_error(y_va, oof_cb[val_idx]):.5f} | "
            f"LightGBM: {root_mean_squared_error(y_va, oof_lgb[val_idx]):.5f} | "
            f"XGBoost: {root_mean_squared_error(y_va, oof_xgb[val_idx]):.5f}"
        )

    # Weighted Ensemble (paper se aage ka step!)
    oof_ens = 0.45 * oof_cb + 0.35 * oof_lgb + 0.20 * oof_xgb
    test_ens = 0.45 * test_cb + 0.35 * test_lgb + 0.20 * test_xgb

    print("\n=== FINAL 5-FOLD OOF RESULTS ===")
    for name, preds in [
        ("CatBoost Regressor", oof_cb),
        ("LightGBM Regressor", oof_lgb),
        ("XGBoost Regressor ", oof_xgb),
        ("Weighted Ensemble ", oof_ens),
    ]:
        rmse = root_mean_squared_error(y, preds)
        r2 = r2_score(y, preds)
        print(f"{name} -> RMSE: {rmse:.5f} | R²: {r2:.5f}")

    # Optional submission CSV for Kaggle verification
    if test_ids is not None:
        sub = pd.DataFrame({"id": test_ids, "accident_risk": np.clip(test_ens, 0.0, 1.0)})
        sub.to_csv("outputs/submission.csv", index=False)
        print("\nSaved test predictions to outputs/submission.csv")

    print(f"Models saved to {MODEL_DIR.resolve()} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    train_ensemble(n_splits=5)