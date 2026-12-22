"""D5: final model (config D), SHAP explanations, error analysis, submission.

Steps:
  1. re-run 5-fold CV with the winning config -> OOF for error analysis
  2. SHAP TreeExplainer on a 20K sample -> global beeswarm + bar plots
  3. decile table: predicted-risk bucket vs actual default rate
  4. train on ALL rows (iterations = 1.1 x mean fold best_iter, no early
     stopping possible without a holdout) -> predict test -> submission.csv

Train and test are prepared TOGETHER so categorical levels align.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FEAT = ROOT / "data" / "features"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
SEED = 42

PARAMS = dict(  # config D from tune.py
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    reg_alpha=0.1, reg_lambda=10.0, min_child_samples=100,
    n_estimators=6000, num_threads=32, seed=SEED, verbose=-1,
)

FEATURE_TABLES = [
    "bureau", "previous_application", "installments", "pos_cash", "credit_card",
]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan)
    df["EMPLOYED_TO_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"].replace(0, np.nan)
    for name in FEATURE_TABLES:
        df = df.merge(pd.read_parquet(FEAT / f"{name}.parquet"),
                      on="SK_ID_CURR", how="left")
    for col in df.select_dtypes("object"):
        df[col] = df[col].astype("category")
    return df


def main() -> None:
    t0 = time.perf_counter()
    train = pd.read_csv(RAW / "application_train.csv")
    test = pd.read_csv(RAW / "application_test.csv")
    y = train.pop("TARGET")
    n_train = len(train)
    both = prepare(pd.concat([train, test], ignore_index=True))
    test_ids = both.loc[n_train:, "SK_ID_CURR"].astype(int)
    both = both.drop(columns=["SK_ID_CURR"])
    X, X_test = both.iloc[:n_train], both.iloc[n_train:]
    print(f"train {X.shape}, test {X_test.shape}")

    # ------------------------------------------------ 1. CV / OOF
    oof = np.zeros(len(X))
    iters = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold0_model = None
    for fold, (tr, va) in enumerate(cv.split(X, y)):
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(X.iloc[tr], y.iloc[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        iters.append(model.best_iteration_)
        if fold == 0:
            fold0_model = model
    auc = roc_auc_score(y, oof)
    print(f"final config OOF AUC: {auc:.5f} (fold iters {iters})")
    np.save(REPORTS / "oof_predictions.npy", oof)

    # ------------------------------------------------ 2. SHAP (20K sample)
    sample = X.sample(20_000, random_state=SEED)
    explainer = shap.TreeExplainer(fold0_model.booster_)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):  # binary: [neg, pos]
        shap_values = shap_values[1]
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=sample.columns)
    top15 = mean_abs.sort_values(ascending=False).head(15)
    print("\ntop 15 features by mean |SHAP|:")
    for name, val in top15.items():
        print(f"  {val:.4f}  {name}")

    shap.summary_plot(shap_values, sample, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    shap.summary_plot(shap_values, sample, plot_type="bar", max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP plots -> {REPORTS}")

    # ------------------------------------------------ 3. decile analysis
    deciles = pd.qcut(oof, 10, labels=False)
    table = (pd.DataFrame({"decile": deciles, "target": y, "pred": oof})
             .groupby("decile")
             .agg(customers=("target", "size"),
                  actual_default_rate=("target", "mean"),
                  mean_predicted=("pred", "mean")))
    table["share_of_all_defaults"] = (
        table["customers"] * table["actual_default_rate"] / y.sum())
    print("\nrisk decile table (0 = safest, 9 = riskiest):")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    table.to_csv(REPORTS / "decile_table.csv")

    # ------------------------------------------------ 4. full retrain + submission
    n_final = int(np.mean(iters) * 1.1)
    print(f"\nretraining on all rows with {n_final} iterations...")
    final = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": n_final})
    final.fit(X, y)
    sub = pd.DataFrame({"SK_ID_CURR": test_ids,
                        "TARGET": final.predict_proba(X_test)[:, 1]})
    sub.to_csv(ROOT / "submission.csv", index=False)
    print(f"submission.csv written ({len(sub):,} rows), total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
