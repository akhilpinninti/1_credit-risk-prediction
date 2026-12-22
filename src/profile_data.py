"""Profile all Home Credit tables in parallel: shapes, keys, missingness, target.

Output feeds the data dictionary, EDA priorities, and join plan.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

TABLES = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
]


def profile(name: str) -> str:
    df = pd.read_csv(RAW / name)
    lines = [f"\n{'='*72}\n{name}: {df.shape[0]:,} rows x {df.shape[1]} cols, "
             f"{df.memory_usage(deep=True).sum() / 1e6:.0f} MB in memory"]
    key_cols = [c for c in df.columns if c.startswith("SK_ID")]
    for k in key_cols:
        lines.append(f"  key {k}: {df[k].nunique():,} distinct")
    if "TARGET" in df.columns:
        lines.append(f"  TARGET rate: {df['TARGET'].mean():.4f} "
                     f"({df['TARGET'].sum():,} positives / {len(df):,})")
    miss = df.isna().mean().sort_values(ascending=False)
    top_miss = miss[miss > 0.4]
    lines.append(f"  cols >40% missing: {len(top_miss)}"
                 + (f" (worst: {top_miss.index[0]} {top_miss.iloc[0]:.0%})" if len(top_miss) else ""))
    n_cat = (df.dtypes == object).sum()
    lines.append(f"  dtypes: {n_cat} categorical, {df.shape[1] - n_cat} numeric")
    num = df.select_dtypes("number").drop(columns=key_cols, errors="ignore")
    if len(num.columns):
        maxes = num.max().sort_values(ascending=False)
        tops = ", ".join(f"{c}={maxes[c]:,.0f}" for c in maxes.index[:3])
        lines.append(f"  largest numeric maxima: {tops}")
    # DAYS_* columns count backwards from application day, so most are <= 0.
    # Positive maxima are either genuine future dates (end/termination dates)
    # or sentinels like 365243 - flag them for a human decision
    days = [c for c in num.columns if c.startswith("DAYS")]
    bad = {c: num[c].max() for c in days if num[c].max() > 0}
    if bad:
        lines.append("  SENTINEL SUSPECTS (positive max in DAYS_* column): "
                     + ", ".join(f"{c}={v:,.0f}" for c, v in bad.items()))
    return "\n".join(lines)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        for report in pool.map(profile, TABLES):
            print(report)
