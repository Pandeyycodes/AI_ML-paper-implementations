"""
LedgerGuard — Step 1: Data Understanding & Cleaning
Profiles the Bao et al. (2020, JAR) fraud dataset, documents cleaning
decisions, and computes the 24-month-gap train/test split boundaries.

Run:  python backend/data_profile.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "data_FraudDetection_JAR2020.csv"
OUT = Path(__file__).resolve().parents[1] / "artifacts"
OUT.mkdir(exist_ok=True)

RAW_VARS = [
    "act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
    "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
    "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f",
]
RATIO_VARS = [
    "dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs",
    "ch_cm", "ch_roa", "issue", "bm", "dpi", "reoa", "EBIT", "ch_fcf",
]
ID_VARS = ["fyear", "gvkey", "p_aaer", "misstate"]


def hr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def main():
    df = pd.read_csv(DATA)

    hr("1. SHAPE & COLUMNS")
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Fiscal years: {int(df.fyear.min())}–{int(df.fyear.max())}")
    print(f"Unique firms (gvkey): {df.gvkey.nunique():,}")
    expected = set(ID_VARS + RAW_VARS + RATIO_VARS)
    missing_cols = expected - set(df.columns)
    extra_cols = set(df.columns) - expected
    print(f"Expected 46 cols present: {expected.issubset(set(df.columns))}")
    if missing_cols:
        print(f"  MISSING columns: {missing_cols}")
    if extra_cols:
        print(f"  EXTRA columns:   {extra_cols}")

    hr("2. FRAUD LABEL (misstate) & AAER CASES (p_aaer)")
    n_pos = int(df.misstate.sum())
    print(f"misstate=1 (fraud firm-years): {n_pos:,}  ({n_pos/len(df)*100:.3f}%)")
    print(f"misstate=0                    : {len(df)-n_pos:,}")
    print(f"Base rate: {n_pos/len(df)*100:.2f}%  (1 in {len(df)//n_pos:,})")
    n_aaer = df.loc[df.misstate == 1, "p_aaer"].nunique()
    print(f"Distinct AAER cases (p_aaer among fraud rows): {n_aaer:,}")
    # firm-years per AAER case: a single case spans multiple mis-stated years
    spans = df.loc[df.misstate == 1].groupby("p_aaer").size()
    print(f"Fraud firm-years per AAER case: mean={spans.mean():.2f}  "
          f"median={int(spans.median())}  max={int(spans.max())}")
    print("-> A naive row-count double-counts multi-year cases; de-dup by p_aaer.")
    print(f"p_aaer non-null on non-fraud rows: {int(df.loc[df.misstate==0,'p_aaer'].notna().sum())}")

    hr("3. MISSING VALUES PER COLUMN (top 20 by count)")
    miss = df.isna().sum().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss) == 0:
        print("No missing values in any column.")
    else:
        for c, n in miss.head(20).items():
            print(f"  {c:14s} {n:8,}  ({n/len(df)*100:5.2f}%)")
    print(f"\nColumns with ANY missing: {int((df.isna().sum()>0).sum())} / {df.shape[1]}")
    print(f"Rows with >=1 missing raw var: "
          f"{int(df[RAW_VARS].isna().any(axis=1).sum()):,} "
          f"({df[RAW_VARS].isna().any(axis=1).mean()*100:.1f}%)")
    print(f"Rows fully complete (raw vars): "
          f"{int((~df[RAW_VARS].isna().any(axis=1)).sum()):,}")

    hr("4. FRAUD DISTRIBUTION ACROSS FISCAL YEARS")
    by_year = df.groupby("fyear").agg(
        n_obs=("misstate", "size"),
        n_fraud=("misstate", "sum"),
        n_aaer=("p_aaer", lambda s: s[df.loc[s.index, "misstate"] == 1].nunique()),
    )
    by_year["rate_%"] = by_year.n_fraud / by_year.n_obs * 100
    print(by_year.to_string(formatters={"rate_%": "{:.2f}".format}))
    print(f"\nTOTAL fraud firm-years: {int(by_year.n_fraud.sum())}   "
          f"(matches misstate sum: {int(by_year.n_fraud.sum())==n_pos})")

    hr("5. IMPUTATION PLAN — median per fiscal year")
    print("Decision: impute NaNs in raw vars with the MEDIAN of the SAME fiscal")
    print("year (not global). Rationale: accounting magnitudes drift over 1990–2014")
    print("(inflation, avg firm size); a within-year median keeps the imputed value")
    print("period-appropriate and avoids leaking cross-year information. Median (not")
    print("mean) resists the heavy right-skew of dollar-denominated accounting items.")
    # demonstrate: how many cells would be filled
    n_cells = int(df[RAW_VARS].isna().sum().sum())
    print(f"Raw-var cells to impute: {n_cells:,} "
          f"({n_cells/(len(df)*len(RAW_VARS))*100:.2f}% of raw matrix)")

    hr("6. 24-MONTH GAP SPLIT BOUNDARIES (Dyck et al. 2010)")
    print("Rule: fraud takes ~24 months on average to surface. So when predicting")
    print("test year T, the training set must END at fiscal year T-2 — a firm-year")
    print("in T-1 may be an undiscovered fraud still mislabeled 0, which would")
    print("contaminate training labels. We therefore leave a 2-year gap.")
    print("\nExpanding-window scheme (train start fixed at first year):")
    first_year = int(df.fyear.min())
    last_year = int(df.fyear.max())
    rows = []
    for test_year in range(first_year + 2, last_year + 1):
        train_end = test_year - 2
        tr = df[(df.fyear >= first_year) & (df.fyear <= train_end)]
        te = df[df.fyear == test_year]
        if tr.misstate.sum() == 0 or te.misstate.sum() == 0:
            continue
        rows.append({
            "test_year": test_year,
            "train_years": f"{first_year}-{train_end}",
            "gap_year": train_end + 1,
            "train_n": len(tr),
            "train_fraud": int(tr.misstate.sum()),
            "test_n": len(te),
            "test_fraud": int(te.misstate.sum()),
        })
    split_df = pd.DataFrame(rows)
    print(split_df.to_string(index=False))
    print(f"\nUsable test years: {split_df.test_year.min()}–{split_df.test_year.max()} "
          f"({len(split_df)} folds)")
    print("Primary held-out evaluation (paper-style): train 1991-2001 -> test 2003+,")
    print("reported as pooled out-of-sample AUC/NDCG across all test folds.")

    # persist machine-readable summary for later steps / frontend
    summary = {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "n_firms": int(df.gvkey.nunique()),
        "fyear_min": first_year,
        "fyear_max": last_year,
        "n_fraud_firmyears": n_pos,
        "base_rate_pct": round(n_pos / len(df) * 100, 4),
        "n_aaer_cases": int(n_aaer),
        "raw_vars": RAW_VARS,
        "ratio_vars": RATIO_VARS,
        "fraud_by_year": {int(y): int(n) for y, n in by_year.n_fraud.items()},
        "obs_by_year": {int(y): int(n) for y, n in by_year.n_obs.items()},
        "splits": rows,
    }
    (OUT / "data_profile.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote machine-readable summary -> {OUT/'data_profile.json'}")


if __name__ == "__main__":
    main()
