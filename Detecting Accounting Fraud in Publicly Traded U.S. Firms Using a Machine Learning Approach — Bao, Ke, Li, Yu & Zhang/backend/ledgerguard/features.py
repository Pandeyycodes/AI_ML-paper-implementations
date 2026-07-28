"""
Step 3 — engineered features, all grounded in accounting-fraud theory.

Every feature is derived only from the 28 raw variables (+ their one-year lag),
so nothing here leaks future information. Groups:
  1. Beneish M-Score components (earnings-manipulation red flags)
  2. Altman Z-Score + components (distress -> fraud incentive)
  3. Year-over-year growth of key items (sudden jumps beat levels)
  4. Firm-size-normalized items (scaled by total assets, cross-firm comparable)
  5. Peer-relative z-scores (unusual vs same-year peers)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import add_lagged

# raw vars we need a one-year lag of for change/ratio features
LAG_COLS = ["rect", "sale", "cogs", "act", "ppegt", "at", "dp", "lct", "dltt",
            "che", "dlc", "invt", "ni", "ib", "ceq", "re", "lt"]

YOY_COLS = ["sale", "at", "rect", "invt", "ni", "cogs", "ceq", "che", "ppegt", "lt", "ib"]

# dollar-denominated items worth expressing as a share of total assets
SCALE_COLS = ["rect", "invt", "sale", "cogs", "ni", "ib", "che", "ppegt", "ceq",
              "lt", "act", "lct", "dltt", "dlc", "re", "ap", "xint"]

BENEISH_COLS = ["b_DSRI", "b_GMI", "b_AQI", "b_SGI", "b_DEPI", "b_TATA", "b_LVGI", "b_Mscore"]
ALTMAN_COLS = ["z_X1", "z_X2", "z_X3", "z_X4", "z_X5", "z_score"]


def _safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def add_beneish(df: pd.DataFrame) -> list[str]:
    """Beneish (1999) manipulation-index components. SGAI is omitted — the
    dataset has no SG&A field — and its term is dropped from the M-score."""
    L = "_lag1"
    df["b_DSRI"] = _safe_div(_safe_div(df.rect, df.sale),
                             _safe_div(df["rect"+L], df["sale"+L]))
    gm = _safe_div(df.sale - df.cogs, df.sale)
    gm_l = _safe_div(df["sale"+L] - df["cogs"+L], df["sale"+L])
    df["b_GMI"] = _safe_div(gm_l, gm)
    aq = 1 - _safe_div(df.act + df.ppegt, df["at"])
    aq_l = 1 - _safe_div(df["act"+L] + df["ppegt"+L], df["at"+L])
    df["b_AQI"] = _safe_div(aq, aq_l)
    df["b_SGI"] = _safe_div(df.sale, df["sale"+L])
    dep = _safe_div(df.dp, df.dp + df.ppegt)
    dep_l = _safe_div(df["dp"+L], df["dp"+L] + df["ppegt"+L])
    df["b_DEPI"] = _safe_div(dep_l, dep)
    # balance-sheet total accruals (Sloan) as the TATA proxy
    d_act = df.act - df["act"+L]
    d_che = df.che - df["che"+L]
    d_lct = df.lct - df["lct"+L]
    d_dlc = df.dlc - df["dlc"+L]
    tata = _safe_div((d_act - d_che) - (d_lct - d_dlc) - df.dp, df["at"])
    df["b_TATA"] = tata
    lev = _safe_div(df.lct + df.dltt, df["at"])
    lev_l = _safe_div(df["lct"+L] + df["dltt"+L], df["at"+L])
    df["b_LVGI"] = _safe_div(lev, lev_l)
    df["b_Mscore"] = (-4.84 + 0.92*df.b_DSRI + 0.528*df.b_GMI + 0.404*df.b_AQI
                      + 0.892*df.b_SGI + 0.115*df.b_DEPI + 4.679*df.b_TATA
                      - 0.327*df.b_LVGI)
    return BENEISH_COLS


def add_altman(df: pd.DataFrame) -> list[str]:
    """Altman (1968) Z-Score. Low Z = distress, a documented fraud incentive."""
    ebit = df.ib + df.xint + df.txt
    df["z_X1"] = _safe_div(df.act - df.lct, df["at"])          # working capital / assets
    df["z_X2"] = _safe_div(df.re, df["at"])                    # retained earnings / assets
    df["z_X3"] = _safe_div(ebit, df["at"])                     # EBIT / assets
    df["z_X4"] = _safe_div(df.prcc_f * df.csho, df["lt"])      # mkt equity / liabilities
    df["z_X5"] = _safe_div(df.sale, df["at"])                  # asset turnover
    df["z_score"] = (1.2*df.z_X1 + 1.4*df.z_X2 + 3.3*df.z_X3
                     + 0.6*df.z_X4 + 1.0*df.z_X5)
    return ALTMAN_COLS


def add_yoy(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in YOY_COLS:
        name = f"yoy_{c}"
        df[name] = _safe_div(df[c] - df[c+"_lag1"], df[c+"_lag1"].abs())
        cols.append(name)
    return cols


def add_size_normalized(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in SCALE_COLS:
        name = f"sn_{c}"
        df[name] = _safe_div(df[c], df["at"])
        cols.append(name)
    return cols


def add_peer_relative(df: pd.DataFrame, base_cols) -> list[str]:
    """Cross-sectional z-score within each fiscal year: how unusual is this firm
    vs its same-year peers? Computed within a single year, so it never crosses
    the train/test time boundary. (A true SIC-industry version is noted as a
    limitation — the dataset ships no industry code; see README.)"""
    cols = []
    for c in base_cols:
        name = f"pz_{c}"
        grp = df.groupby("fyear")[c]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0, np.nan)
        df[name] = ((df[c] - mu) / sd).clip(-8, 8)
        cols.append(name)
    return cols


def production_feature_cols(eng: list[str]) -> list[str]:
    """The set carried into the deployed model + SHAP: raw 28 + Beneish + Altman
    + size-normalized. Chosen in the Step 3 ablation (best top-of-list NDCG@1%,
    contains the fraud-theory features SHAP needs; peer-z/yoy added noise to XGB)."""
    from .data import RAW_VARS
    sn = [c for c in eng if c.startswith("sn_")]
    return RAW_VARS + BENEISH_COLS + ALTMAN_COLS + sn


def build_features(df: pd.DataFrame):
    """Return (df_with_features, engineered_feature_cols). Levels/lags added
    once on the full frame; per-year imputation happens later inside folds."""
    df = add_lagged(df, LAG_COLS)
    eng = []
    eng += add_beneish(df)
    eng += add_altman(df)
    eng += add_yoy(df)
    sn = add_size_normalized(df)
    eng += sn
    # peer-relative applied to the size-normalized ratios (comparable across firms)
    eng += add_peer_relative(df, sn)
    # clean infinities
    df[eng] = df[eng].replace([np.inf, -np.inf], np.nan)
    return df, eng
