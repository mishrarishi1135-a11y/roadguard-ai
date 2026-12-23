from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_eda(train_path: Path, test_path: Path, target_col: str = "accident_risk") -> None:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("=== DATASET SHAPES ===")
    print(f"Train: {train_df.shape} | Memory: {train_df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"Test:  {test_df.shape} | Memory: {test_df.memory_usage(deep=True).sum() / 1e6:.2f} MB")

    # 1. Missing values & Duplicates check
    print("\n=== MISSING VALUES (TRAIN) ===")
    missing_train = train_df.isnull().sum()
    print(missing_train[missing_train > 0] if missing_train.sum() > 0 else "None")

    print("\n=== MISSING VALUES (TEST) ===")
    missing_test = test_df.isnull().sum()
    print(missing_test[missing_test > 0] if missing_test.sum() > 0 else "None")

    print(f"\nDuplicate rows in Train (excluding id): {train_df.drop(columns=['id'], errors='ignore').duplicated().sum()}")

    # 2. Target distribution (if exists)
    if target_col in train_df.columns:
        print(f"\n=== TARGET SUMMARY: {target_col} ===")
        print(train_df[target_col].describe())

        plt.figure(figsize=(8, 4))
        plt.hist(train_df[target_col].dropna(), bins=40, color="#2563eb", edgecolor="white", alpha=0.9)
        plt.title(f"Distribution of {target_col}")
        plt.xlabel(target_col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "eda_target_dist.png", dpi=150)
        plt.close()

    # 3. Numeric vs Categorical summary
    cat_cols = train_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [
        c for c in train_df.select_dtypes(include=[np.number]).columns
        if c not in ("id", target_col)
    ]
    print(f"\nNumeric cols ({len(num_cols)}): {num_cols}")
    print(f"Categorical cols ({len(cat_cols)}): {cat_cols}")

    # 4. Correlation heatmap for numeric features (O(k^2) fast matrix plot)
    if num_cols and target_col in train_df.columns:
        corr = train_df[num_cols + [target_col]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr.columns, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Numeric Feature Correlation Matrix")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "eda_correlation.png", dpi=150)
        plt.close()

    print(f"\nEDA plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run_eda(DATA_DIR / "train.csv", DATA_DIR / "test.csv")