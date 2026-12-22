"""Score the exported artifacts the way the service will, and compare with the training run.

Loads models/model.txt with lgb.Booster (no training objects), reads models/test_features.parquet,
restores the 16 categorical columns with the frozen vocabularies from models/schema.json, predicts,
and checks, failing (exit 1) unless every difference is exactly 0:
  - served-path probability and raw score vs the export-time values in the 200-row regression
    fixture (the saved model plus the parquet round trip reproduce the in-memory model);
  - served-path probability vs submission.csv over all 48,744 test applicants.
Only then does it write models/submission_served.csv (served-path predictions, for a Kaggle late
submission, so the leaderboard score belongs to the exact artifact that is served) and print the
SHA-256 of the three files the service pins: pin exactly this verified set. Nothing here is committed.
"""
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PINNED = ("model.txt", "schema.json", "test_features.parquet")


def load_features(schema: dict) -> pd.DataFrame:
    df = pd.read_parquet(MODELS / "test_features.parquet")
    for col, vocab in schema["categorical"].items():
        df[col] = pd.Categorical(df[col].astype("object"), categories=vocab)
    return df


def main() -> int:
    schema = json.loads((MODELS / "schema.json").read_text(encoding="utf-8"))
    model_text = (MODELS / "model.txt").read_text(encoding="utf-8")
    print("pandas_categorical in model.txt:", "pandas_categorical:" in model_text)
    booster = lgb.Booster(model_str=model_text)

    df = load_features(schema)
    ids = df.pop("SK_ID_CURR").to_numpy()
    if list(df.columns) != schema["features"]:
        print("FAILED: feature order differs from schema.json")
        return 1
    p = booster.predict(df)

    fixture = json.loads((MODELS / "regression_fixture.json").read_text(encoding="utf-8"))
    pos = {int(i): k for k, i in enumerate(ids)}
    at = [pos[r["SK_ID_CURR"]] for r in fixture["rows"]]
    raw = booster.predict(df.iloc[at], raw_score=True)
    fx_p = float(np.max(np.abs(p[at] - np.array([r["probability"] for r in fixture["rows"]]))))
    fx_raw = float(np.max(np.abs(raw - np.array([r["raw_score"] for r in fixture["rows"]]))))
    print(f"fixture rows {len(at)}: max |served path - export time| probability {fx_p:.3g}, raw score {fx_raw:.3g}")

    # round_trip: pandas' default float parser is not exact, and would report a ~1e-16 gap
    # between two identical sets of doubles.
    sub = pd.read_csv(ROOT / "submission.csv", float_precision="round_trip")
    if not (sub["SK_ID_CURR"].to_numpy() == ids).all():
        print("FAILED: row order differs from submission.csv")
        return 1
    sub_diff = float(np.max(np.abs(p - sub["TARGET"].to_numpy())))
    print(f"all {len(p):,} test applicants: max |served path - submission.csv| = {sub_diff:.3g}")

    if fx_p or fx_raw or sub_diff:
        print("FAILED: the exported artifacts do not reproduce the scored model; do not pin them")
        return 1
    out = MODELS / "submission_served.csv"
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": p}).to_csv(out, index=False)
    print(f"wrote {out.relative_to(ROOT)} ({len(p):,} rows)")
    for name in PINNED:
        print(f"sha256 {hashlib.sha256((MODELS / name).read_bytes()).hexdigest()}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
