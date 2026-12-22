"""Export the final model for serving, and prove it is the model that was scored on Kaggle.

Reproduces finalize.py exactly (same prepare(), same params, same folds), then:
  1. re-runs the 5-fold CV and compares the OOF predictions with the committed
     reports/oof_predictions.npy (reproducibility check);
  2. retrains on all rows with n_estimators = int(1.1 x mean fold best_iter), predicts the
     test set and compares with the local submission.csv that was uploaded to Kaggle
     (max abs difference; only 0 means "the served model is the scored model");
  3. only if both differences are exactly 0, writes the serving artifacts to models/ (gitignored,
     never committed: everything here is derived from competition data that may not be
     redistributed) and prints the SHA-256 of the three files the service pins:
       model.txt                LightGBM text model; carries the frozen categorical mappings
       schema.json              196 feature names in order, 16 categorical vocabularies,
                                decile cut points, versions, SHA-256 of model.txt
       test_features.parquet    48,744 test applicants x 196 features, keyed by SK_ID_CURR
       regression_fixture.json  fixed sample of 200 applicants with export-time probabilities
                                and raw scores; scripts/check_parity.py scores the same ids

Decile cut points come from the committed OOF predictions (cross-validation models), the same
numbers behind reports/decile_table.csv. On the Kaggle test applicants the deciles are not 10%
each. schema.json records the test-set shares for both the full-data model and the average of
the five fold models: the fold models show the same skew, so it comes mainly from the test
population scoring lower, not from the switch to the full-data model. The README states this.
"""
import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finalize import PARAMS, SEED, prepare  # noqa: E402  (identical preparation and params)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
OUT = ROOT / "models"
FIXTURE_N = 200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    for name in ("lightgbm", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "narwhals"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def decile_shares(p: np.ndarray, edges: np.ndarray) -> list[float]:
    """Share of p in each fixed decile (right-closed bins, clipped to the outer edges)."""
    k = pd.cut(np.clip(p, edges[0], edges[-1]), bins=edges, labels=False, include_lowest=True)
    return [round(float(s), 4) for s in np.bincount(np.asarray(k, dtype=int), minlength=10) / len(p)]


def main() -> None:
    t0 = time.perf_counter()
    train = pd.read_csv(RAW / "application_train.csv")
    test = pd.read_csv(RAW / "application_test.csv")
    y = train.pop("TARGET")
    n_train = len(train)
    both = prepare(pd.concat([train, test], ignore_index=True))
    test_ids = both.loc[n_train:, "SK_ID_CURR"].astype(int).to_numpy()
    both = both.drop(columns=["SK_ID_CURR"])
    X, X_test = both.iloc[:n_train], both.iloc[n_train:]
    print(f"train {X.shape}, test {X_test.shape}")

    # ---------------------------------------------------------------- 1. CV, same as finalize.py
    oof = np.zeros(len(X))
    iters = []
    p_folds = np.zeros(len(X_test))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X, y):
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(150, verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        p_folds += model.predict_proba(X_test)[:, 1] / cv.get_n_splits()
        iters.append(int(model.best_iteration_))
    committed_oof = np.load(REPORTS / "oof_predictions.npy")
    oof_diff = float(np.max(np.abs(oof - committed_oof)))
    print(f"OOF AUC {roc_auc_score(y, oof):.5f}, fold iters {iters}, "
          f"max |OOF - committed OOF| = {oof_diff:.3g}")

    # ---------------------------------------------------------------- 2. full retrain vs submission.csv
    n_final = int(np.mean(iters) * 1.1)
    final = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": n_final})
    final.fit(X, y)
    p_test = final.predict_proba(X_test)[:, 1]
    # round_trip: pandas' default float parser is not exact, and would report a ~1e-16 gap
    # between two identical sets of doubles.
    sub = pd.read_csv(ROOT / "submission.csv", float_precision="round_trip")
    if not (sub["SK_ID_CURR"].to_numpy() == test_ids).all():
        raise SystemExit("submission.csv row order differs")
    sub_diff = float(np.max(np.abs(p_test - sub["TARGET"].to_numpy())))
    print(f"n_final {n_final}; max |new test predictions - submission.csv| = {sub_diff:.3g}")
    if oof_diff != 0 or sub_diff != 0:
        print("not the scored model (see the two differences above): nothing written")
        raise SystemExit(1)

    # ---------------------------------------------------------------- 3. artifacts
    booster = final.booster_
    OUT.mkdir(exist_ok=True)
    model_path = OUT / "model.txt"
    booster.save_model(str(model_path))

    cats = {c: [str(v) for v in X[c].cat.categories] for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)}
    _, edges = pd.qcut(committed_oof, 10, retbins=True, labels=False)
    schema = {
        "features": list(X.columns),
        "n_features": int(X.shape[1]),
        "categorical": cats,
        "n_trees": int(booster.num_trees()),
        "n_estimators": n_final,
        "cv_best_iterations": iters,
        "decile_cut_points": [float(e) for e in edges],
        "decile_cut_points_source": "committed 5-fold OOF predictions (cross-validation models); "
                                    "the served model is the full-data model",
        "test_decile_shares": {"full_data_model": decile_shares(p_test, edges),
                               "cv_fold_average": decile_shares(p_folds, edges)},
        "mean_probability": {"test_full_data_model": float(p_test.mean()),
                             "test_cv_fold_average": float(p_folds.mean()), "oof": float(committed_oof.mean())},
        "max_abs_oof_vs_committed": oof_diff,
        "max_abs_test_vs_submission": sub_diff,
        "contributions": "LightGBM pred_contrib: additive contributions to the log-odds (raw score), "
                         "not to the probability",
        "versions": versions(),
        "model_sha256": sha256(model_path),
    }
    (OUT / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    feats = X_test.copy()
    feats.insert(0, "SK_ID_CURR", test_ids)
    feats.to_parquet(OUT / "test_features.parquet", index=False)

    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(X_test), size=FIXTURE_N, replace=False))
    sample = X_test.iloc[pick]
    raw = booster.predict(sample, raw_score=True)
    fixture = {
        "note": "export-time predictions of the exported model on a fixed test-set sample; derived "
                "from competition data, never committed",
        "model_sha256": schema["model_sha256"],
        "rows": [{"SK_ID_CURR": int(test_ids[i]), "probability": float(p_test[i]), "raw_score": float(raw[k])}
                 for k, i in enumerate(pick)],
    }
    (OUT / "regression_fixture.json").write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    size_mb = model_path.stat().st_size / 1e6
    print(f"model.txt {size_mb:.1f} MB, {booster.num_trees()} trees, sha256 {schema['model_sha256'][:12]}")
    print(f"categorical columns {len(cats)}, features {X.shape[1]}, decile cut points {len(edges)}")
    for label, shares in schema["test_decile_shares"].items():
        print(f"test decile shares, {label}: {shares}")
    print(f"mean probability: {schema['mean_probability']}")
    for name in ("model.txt", "schema.json", "test_features.parquet"):
        print(f"sha256 {sha256(OUT / name)}  {name}")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
