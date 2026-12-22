"""D2 model: application features + all cross-table aggregates, same CV as baseline.

Same folds, seed, and learning params as baseline.py; only the iteration cap
and early-stopping patience are larger (measured non-binding), so the AUC
delta is attributable to the added features (71 aggregates + 4 domain ratios).
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FEAT = ROOT / "data" / "features"
SEED = 42
N_THREADS = 32

FEATURE_TABLES = [
    "bureau", "previous_application", "installments", "pos_cash", "credit_card",
]


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(RAW / "application_train.csv")
    y = df.pop("TARGET")
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    # domain ratios on the application itself
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan)
    df["EMPLOYED_TO_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"].replace(0, np.nan)

    for name in FEATURE_TABLES:
        feats = pd.read_parquet(FEAT / f"{name}.parquet")
        df = df.merge(feats, on="SK_ID_CURR", how="left")

    df = df.drop(columns=["SK_ID_CURR"])
    for col in df.select_dtypes("object"):
        df[col] = df[col].astype("category")
    return df, y


def main() -> None:
    t0 = time.perf_counter()
    X, y = load_dataset()
    print(f"features: {X.shape[1]}, rows: {len(X):,}")

    params = dict(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        n_estimators=4000, num_threads=N_THREADS, seed=SEED, verbose=-1,
    )

    oof = np.zeros(len(X))
    importances = np.zeros(X.shape[1])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(cv.split(X, y)):
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X.iloc[tr], y.iloc[tr],
            eval_set=[(X.iloc[va], y.iloc[va])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        importances += model.feature_importances_ / cv.get_n_splits()
        print(f"fold {fold}: AUC {roc_auc_score(y.iloc[va], oof[va]):.5f} "
              f"(best_iter {model.best_iteration_})")

    print(f"\nOOF AUC (application + all aggregates): {roc_auc_score(y, oof):.5f}")
    print("baseline was 0.75857 (application only)")

    top = (pd.Series(importances, index=X.columns)
           .sort_values(ascending=False).head(20))
    print("\ntop 20 features by split importance:")
    for name, imp in top.items():
        print(f"  {imp:8.1f}  {name}")
    print(f"\ntotal {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
