"""
LedgerGuard — Step 3: expanded feature set & ablation.

Shows the engineered features earn their place: baseline 28 raw vars vs
baseline + each engineered group vs baseline + everything, on the same
24-month-gap pooled 2003-2008 window, AUC/NDCG@k only. Also fits XGBoost on
the full set (the model carried into SHAP + the frontend).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.data import (RAW_VARS, LABEL, HEADLINE_TEST_YEARS,
                              load_raw, make_folds, impute_train_test)
from ledgerguard.features import (build_features, BENEISH_COLS, ALTMAN_COLS)
from ledgerguard.metrics import evaluate, format_metrics
from ledgerguard.models import make_rusboost, make_xgb

ART = Path(__file__).resolve().parent.parent / "artifacts"


def cols_with_flags(train, feature_cols):
    """feature list + isna flags only for columns that were actually missing."""
    flags = [c + "_isna" for c in feature_cols
             if (c + "_isna") in train.columns and train[c + "_isna"].sum() > 0]
    return feature_cols + flags


def run(df, feature_cols, name, model="rusboost"):
    pooled_true, pooled_score = [], []
    per_year = {}
    for tr, te, T in make_folds(df, feature_cols, test_years=HEADLINE_TEST_YEARS):
        tr, te = impute_train_test(tr, te, feature_cols)
        feats = cols_with_flags(tr, feature_cols)
        Xtr, ytr = tr[feats].values, tr[LABEL].values
        Xte, yte = te[feats].values, te[LABEL].values
        if model == "rusboost":
            clf = make_rusboost()
        else:
            spw = (ytr == 0).sum() / max(1, (ytr == 1).sum())
            clf = make_xgb(scale_pos_weight=spw)
        clf.fit(Xtr, ytr)
        score = clf.predict_proba(Xte)[:, 1]
        per_year[T] = evaluate(yte, score)
        pooled_true.append(yte)
        pooled_score.append(score)
    pooled = evaluate(np.concatenate(pooled_true), np.concatenate(pooled_score))
    print(f"  {name:<34}{format_metrics(pooled)}")
    return {"pooled": pooled, "per_year": {int(k): v for k, v in per_year.items()},
            "n_features": len(feature_cols)}


def main():
    t0 = time.time()
    df = load_raw()
    df, eng = build_features(df)
    yoy = [c for c in eng if c.startswith("yoy_")]
    sn = [c for c in eng if c.startswith("sn_")]
    pz = [c for c in eng if c.startswith("pz_")]
    print(f"Engineered {len(eng)} features: Beneish({len(BENEISH_COLS)}) "
          f"Altman({len(ALTMAN_COLS)}) YoY({len(yoy)}) SizeNorm({len(sn)}) "
          f"PeerZ({len(pz)})\n")

    results = {}
    print("=== RUSBoost ablation (pooled 2003-2008) ===")
    results["raw28"] = run(df, RAW_VARS, "baseline: 28 raw")
    results["raw+beneish"] = run(df, RAW_VARS + BENEISH_COLS, "+ Beneish M-Score")
    results["raw+altman"] = run(df, RAW_VARS + ALTMAN_COLS, "+ Altman Z-Score")
    results["raw+yoy"] = run(df, RAW_VARS + yoy, "+ YoY changes")
    results["raw+sizenorm"] = run(df, RAW_VARS + sn, "+ size-normalized")
    results["raw+peerz"] = run(df, RAW_VARS + pz, "+ peer-relative z")
    results["raw+all"] = run(df, RAW_VARS + eng, "+ ALL engineered")

    print("\n=== XGBoost (full expanded set — carried to SHAP/frontend) ===")
    results["xgb_raw28"] = run(df, RAW_VARS, "XGB: 28 raw", model="xgb")
    results["xgb_all"] = run(df, RAW_VARS + eng, "XGB: raw + ALL engineered", model="xgb")

    print("\n" + "=" * 78)
    print("STEP 3 SUMMARY — pooled OOS 2003-2008")
    print("=" * 78)
    print(f"{'configuration':<34}{'#feat':>6}{'AUC':>9}{'NDCG@1%':>9}{'NDCG@5%':>9}{'NDCG@10%':>10}")
    order = ["raw28", "raw+beneish", "raw+altman", "raw+yoy", "raw+sizenorm",
             "raw+peerz", "raw+all", "xgb_raw28", "xgb_all"]
    labels = {"raw28": "RUS 28 raw (baseline)", "raw+beneish": "RUS +Beneish",
              "raw+altman": "RUS +Altman", "raw+yoy": "RUS +YoY",
              "raw+sizenorm": "RUS +size-norm", "raw+peerz": "RUS +peer-z",
              "raw+all": "RUS +ALL engineered", "xgb_raw28": "XGB 28 raw",
              "xgb_all": "XGB +ALL engineered"}
    base_auc = results["raw28"]["pooled"]["auc"]
    for k in order:
        p = results[k]["pooled"]
        d = p["auc"] - base_auc
        print(f"{labels[k]:<34}{results[k]['n_features']:>6}{p['auc']:>9.4f}"
              f"{p['ndcg@1pct']:>9.4f}{p['ndcg@5pct']:>9.4f}{p['ndcg@10pct']:>10.4f}"
              + (f"  ({d:+.4f})" if k != "raw28" else ""))

    (ART / "step3_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {ART/'step3_results.json'}   [{time.time()-t0:.0f}s total]")


if __name__ == "__main__":
    main()
