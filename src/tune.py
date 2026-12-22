"""D4: controlled comparison of model configs on identical folds.

Not a blind grid search - each config isolates ONE question:
  A  params from train.py (reference; iteration cap raised, non-binding)
  B  A + scale_pos_weight (does reweighting the 8% positive class help AUC?)
  C  A + more capacity (num_leaves 63) + slower lr 0.03 (fit/underfit check)
  D  C + stronger regularization (L1/L2 + min_child_samples)
Same folds, same seed everywhere -> deltas are attributable.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_dataset  # noqa: E402  (same data, same prep)

SEED = 42
BASE = dict(
    objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    n_estimators=6000, num_threads=32, seed=SEED, verbose=-1,
)

CONFIGS = {
    "A_reference": {},
    "B_pos_weight": {"scale_pos_weight": 11.4},
    "C_capacity": {"num_leaves": 63, "learning_rate": 0.03},
    "D_capacity_reg": {"num_leaves": 63, "learning_rate": 0.03,
                       "reg_alpha": 0.1, "reg_lambda": 10.0,
                       "min_child_samples": 100},
}


def run(name: str, overrides: dict, X, y, cv) -> float:
    t0 = time.perf_counter()
    params = {**BASE, **overrides}
    oof = np.zeros(len(X))
    iters = []
    for tr, va in cv.split(X, y):
        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[tr], y.iloc[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        iters.append(model.best_iteration_)
    auc = roc_auc_score(y, oof)
    print(f"{name:16} OOF AUC {auc:.5f}  (iters {min(iters)}-{max(iters)}, "
          f"{time.perf_counter()-t0:.0f}s)")
    return auc


if __name__ == "__main__":
    X, y = load_dataset()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"features: {X.shape[1]}, rows: {len(X):,}\n")
    results = {name: run(name, ov, X, y, cv) for name, ov in CONFIGS.items()}
    best = max(results, key=results.get)
    print(f"\nbest: {best} ({results[best]:.5f})")
