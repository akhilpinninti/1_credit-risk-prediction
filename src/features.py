"""D2: aggregate the six relational side-tables into customer-level features.

Each source table is processed independently and written to
data/features/<table>.parquet keyed by SK_ID_CURR, so train.py can join
any subset and improvements stay attributable per table. Tables are
handled sequentially to keep peak memory bounded (32 GB machine,
bureau_balance alone is 27M rows); each block frees its frames when done.

Feature design notes (what a credit analyst would ask):
  bureau            "how much external debt, how overdue, how recent?"
  bureau_balance    "monthly payment status history on external credits"
  previous_app      "how often was this person refused before?"
  installments      "do they pay on time, and in full?"
  pos_cash          "days-past-due on point-of-sale/cash loans"
  credit_card       "how hard do they ride their credit limit?"
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "features"
OUT.mkdir(parents=True, exist_ok=True)


def flatten(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df.columns = [f"{prefix}_{a}_{b}".upper() for a, b in df.columns]
    return df.reset_index()


def save(df: pd.DataFrame, name: str, t0: float) -> None:
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name}: {df.shape[0]:,} customers x {df.shape[1]-1} features "
          f"({time.perf_counter()-t0:.0f}s)")


def bureau_features() -> None:
    t0 = time.perf_counter()
    bb = pd.read_csv(RAW / "bureau_balance.csv")
    # month-level status: 0..5 = days-past-due bucket, C = closed, X = unknown
    bb["DPD_LEVEL"] = pd.to_numeric(bb["STATUS"], errors="coerce")  # NaN for C/X
    per_credit = bb.groupby("SK_ID_BUREAU").agg(
        MONTHS=("MONTHS_BALANCE", "size"),
        DPD_MAX=("DPD_LEVEL", "max"),
        DPD_MEAN=("DPD_LEVEL", "mean"),
        MONTHS_OVERDUE=("DPD_LEVEL", lambda s: (s > 0).sum()),
    )
    del bb

    b = pd.read_csv(RAW / "bureau.csv").join(per_credit, on="SK_ID_BUREAU")
    del per_credit
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["DEBT_RATIO"] = b["AMT_CREDIT_SUM_DEBT"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    agg = b.groupby("SK_ID_CURR").agg({
        "SK_ID_BUREAU": ["count"],
        "IS_ACTIVE": ["sum", "mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_SUM": ["sum", "mean", "max"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum", "max"],
        "DEBT_RATIO": ["mean", "max"],
        "DAYS_CREDIT": ["min", "max", "mean"],       # credit history depth/recency
        "CREDIT_TYPE": ["nunique"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "DPD_MAX": ["max", "mean"],
        "DPD_MEAN": ["mean"],
        "MONTHS_OVERDUE": ["sum"],
        "MONTHS": ["sum"],
    })
    save(flatten(agg, "BURO"), "bureau", t0)


def previous_app_features() -> None:
    t0 = time.perf_counter()
    p = pd.read_csv(RAW / "previous_application.csv")
    p["IS_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["IS_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    p["ASK_VS_GIVEN"] = p["AMT_APPLICATION"] / p["AMT_CREDIT"].replace(0, np.nan)
    agg = p.groupby("SK_ID_CURR").agg({
        "SK_ID_PREV": ["count"],
        "IS_REFUSED": ["sum", "mean"],
        "IS_APPROVED": ["mean"],
        "AMT_APPLICATION": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max"],
        "ASK_VS_GIVEN": ["mean", "max"],
        "AMT_DOWN_PAYMENT": ["mean"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "max"],
    })
    save(flatten(agg, "PREV"), "previous_application", t0)


def installments_features() -> None:
    t0 = time.perf_counter()
    ins = pd.read_csv(RAW / "installments_payments.csv")
    ins["LATE_DAYS"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]
    ins["IS_LATE"] = (ins["LATE_DAYS"] > 0).astype(int)
    ins["PAY_RATIO"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"].replace(0, np.nan)
    ins["UNDERPAID"] = (ins["PAY_RATIO"] < 0.99).astype(int)
    recent = ins[ins["DAYS_INSTALMENT"] >= -365]
    agg = ins.groupby("SK_ID_CURR").agg({
        "SK_ID_PREV": ["nunique"],
        "LATE_DAYS": ["max", "mean"],
        "IS_LATE": ["mean", "sum"],
        "PAY_RATIO": ["mean", "min"],
        "UNDERPAID": ["mean"],
        "AMT_PAYMENT": ["sum", "mean"],
    })
    agg_r = recent.groupby("SK_ID_CURR").agg({
        "IS_LATE": ["mean"],
        "LATE_DAYS": ["max"],
    })
    out = flatten(agg, "INST").merge(
        flatten(agg_r, "INST_12M"), on="SK_ID_CURR", how="left")
    save(out, "installments", t0)


def pos_cash_features() -> None:
    t0 = time.perf_counter()
    pos = pd.read_csv(RAW / "POS_CASH_balance.csv")
    pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype(int)
    agg = pos.groupby("SK_ID_CURR").agg({
        "SK_ID_PREV": ["nunique"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
        "IS_DPD": ["mean"],
        "MONTHS_BALANCE": ["size"],
    })
    save(flatten(agg, "POS"), "pos_cash", t0)


def credit_card_features() -> None:
    t0 = time.perf_counter()
    cc = pd.read_csv(RAW / "credit_card_balance.csv")
    cc["UTILIZATION"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype(int)
    agg = cc.groupby("SK_ID_CURR").agg({
        "SK_ID_PREV": ["nunique"],
        "UTILIZATION": ["mean", "max"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean", "sum"],
        "CNT_DRAWINGS_CURRENT": ["mean"],
        "SK_DPD": ["max", "mean"],
        "IS_DPD": ["mean"],
        "MONTHS_BALANCE": ["size"],
    })
    save(flatten(agg, "CC"), "credit_card", t0)


if __name__ == "__main__":
    total = time.perf_counter()
    bureau_features()
    previous_app_features()
    installments_features()
    pos_cash_features()
    credit_card_features()
    print(f"\nall feature tables written to {OUT} in {time.perf_counter()-total:.0f}s")
