"""D1 baseline: LightGBM on application_train only, 5-fold stratified CV.

Establishes the floor every later feature set must beat. No tuning, no
external tables - deliberately simple so improvements are attributable.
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
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SEED = 42
N_THREADS = 24  # leave headroom for the concurrent training session's dataloaders


def load_application() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(RAW / "application_train.csv")
    y = df.pop("TARGET")
    df = df.drop(columns=["SK_ID_CURR"])
    # known data quirk: DAYS_EMPLOYED uses 365243 as a "not employed" sentinel
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    for col in df.select_dtypes("object"):
        df[col] = df[col].astype("category")
    return df, y


def main() -> None:
    t0 = time.perf_counter()
    X, y = load_application()
    print(f"features: {X.shape[1]}, rows: {len(X):,}, positives: {y.mean():.4f}")

    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        n_estimators=2000,
        num_threads=N_THREADS,
        seed=SEED,
        verbose=-1,
    )

    oof = np.zeros(len(X))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(cv.split(X, y)):
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X.iloc[tr], y.iloc[tr],
            eval_set=[(X.iloc[va], y.iloc[va])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        print(f"fold {fold}: AUC {roc_auc_score(y.iloc[va], oof[va]):.5f} "
              f"(best_iter {model.best_iteration_})")

    print(f"\nOOF AUC (application table only): {roc_auc_score(y, oof):.5f}")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
