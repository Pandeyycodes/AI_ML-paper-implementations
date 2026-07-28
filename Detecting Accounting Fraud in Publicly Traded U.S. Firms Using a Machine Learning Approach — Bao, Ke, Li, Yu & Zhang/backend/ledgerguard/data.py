"""Data loading, per-year median imputation, and 24-month-gap fold generation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "data_FraudDetection_JAR2020.csv"

RAW_VARS = [
    "act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
    "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
    "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f",
]
RATIO_VARS = [
    "dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs",
    "ch_cm", "ch_roa", "issue", "bm", "dpi", "reoa", "EBIT", "ch_fcf",
]
LABEL = "misstate"

# Paper-style headline test window (confirmed with user).
HEADLINE_TEST_YEARS = (2003, 2004, 2005, 2006, 2007, 2008)
GAP_YEARS = 2  # 24-month gap: train ends at T-2 when testing year T


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
    return df


def add_lagged(df: pd.DataFrame, cols, suffix="_lag1") -> pd.DataFrame:
    """Add prior-fiscal-year values per firm. Only valid when the previous row
    for that gvkey is exactly one fiscal year earlier (guards against gaps)."""
    df = df.sort_values(["gvkey", "fyear"]).copy()
    g = df.groupby("gvkey")
    prev_year = g["fyear"].shift(1)
    contiguous = (df["fyear"] - prev_year) == 1
    for c in cols:
        lagged = g[c].shift(1)
        df[c + suffix] = lagged.where(contiguous)
    return df


def impute_by_year(df: pd.DataFrame, cols, add_flags=True) -> pd.DataFrame:
    """Median imputation within each fiscal year. Adds <col>_isna flags so the
    model can still see that a value was originally missing (e.g. a firm's first
    year, where change-variables are undefined)."""
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        if add_flags:
            df[c + "_isna"] = df[c].isna().astype(np.int8)
        med = df.groupby("fyear")[c].transform("median")
        df[c] = df[c].fillna(med)
        # any residual NaN (year with all-missing) -> global median
        df[c] = df[c].fillna(df[c].median())
    return df


def make_folds(df: pd.DataFrame, feature_cols, test_years=HEADLINE_TEST_YEARS,
               gap=GAP_YEARS, first_year=None):
    """Yield (train_df, test_df, test_year) with an expanding window that ends
    `gap` years before each test year. Imputation is FIT on the training slice
    only (median per year computed within train), then applied to test to avoid
    look-ahead leakage."""
    if first_year is None:
        first_year = int(df.fyear.min())
    for T in test_years:
        train_end = T - gap
        tr = df[(df.fyear >= first_year) & (df.fyear <= train_end)].copy()
        te = df[df.fyear == T].copy()
        if len(tr) == 0 or len(te) == 0:
            continue
        yield tr, te, T


def impute_train_test(train, test, cols):
    """Median-per-year imputation with medians learned on TRAIN only.

    Per-year medians come from train; for a test year unseen in train we fall
    back to the train pooled median. Missing-flags are added on both sides.
    """
    train = train.copy()
    test = test.copy()
    for c in cols:
        if c not in train.columns:
            continue
        train[c + "_isna"] = train[c].isna().astype(np.int8)
        test[c + "_isna"] = test[c].isna().astype(np.int8)
        year_med = train.groupby("fyear")[c].median()
        pooled = train[c].median()
        train[c] = train[c].fillna(train["fyear"].map(year_med)).fillna(pooled)
        test[c] = test[c].fillna(test["fyear"].map(year_med)).fillna(pooled)
    return train, test
