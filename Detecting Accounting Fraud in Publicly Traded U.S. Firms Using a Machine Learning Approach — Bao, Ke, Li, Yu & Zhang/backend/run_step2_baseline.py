"""
LedgerGuard — Step 2: Baseline replication.

RUSBoost on the 28 raw accounting variables vs the 14 pre-built ratios,
evaluated ONLY with AUC + NDCG@k on the pooled 2003-2008 test window with the
24-month gap. Replicates the paper's core finding: raw variables beat ratios.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.data import (RAW_VARS, RATIO_VARS, LABEL, HEADLINE_TEST_YEARS,
                              load_raw, make_folds, impute_train_test)
from ledgerguard.metrics import evaluate, format_metrics
from ledgerguard.models import make_rusboost

ART = Path(__file__).resolve().parent.parent / "artifacts"
ART.mkdir(exist_ok=True)


def run_feature_set(df, feature_cols, name):
    print(f"\n### Feature set: {name}  ({len(feature_cols)} features)")
    pooled_true, pooled_score = [], []
    per_year = {}
    for tr, te, T in make_folds(df, feature_cols, test_years=HEADLINE_TEST_YEARS):
        tr, te = impute_train_test(tr, te, feature_cols)
        Xtr, ytr = tr[feature_cols].values, tr[LABEL].values
        Xte, yte = te[feature_cols].values, te[LABEL].values
        t0 = time.time()
        clf = make_rusboost()
        clf.fit(Xtr, ytr)
        score = clf.predict_proba(Xte)[:, 1]
        m = evaluate(yte, score)
        per_year[T] = m
        pooled_true.append(yte)
        pooled_score.append(score)
        print(f"  test {T}: {format_metrics(m)}  [{time.time()-t0:.0f}s]")
    yt = np.concatenate(pooled_true)
    ys = np.concatenate(pooled_score)
    pooled = evaluate(yt, ys)
    print(f"  POOLED 2003-2008: {format_metrics(pooled)}")
    return {"pooled": pooled, "per_year": {int(k): v for k, v in per_year.items()}}


def main():
    df = load_raw()
    results = {}
    results["raw28"] = run_feature_set(df, RAW_VARS, "28 RAW accounting variables")
    results["ratio14"] = run_feature_set(df, RATIO_VARS, "14 pre-built RATIOS")

    print("\n" + "=" * 78)
    print("STEP 2 SUMMARY — pooled out-of-sample 2003-2008 (RUSBoost)")
    print("=" * 78)
    hdr = f"{'feature set':<24}{'AUC':>8}{'NDCG@1%':>10}{'NDCG@5%':>10}{'NDCG@10%':>10}"
    print(hdr)
    for key, label in [("raw28", "28 raw variables"), ("ratio14", "14 ratios")]:
        p = results[key]["pooled"]
        print(f"{label:<24}{p['auc']:>8.4f}{p['ndcg@1pct']:>10.4f}"
              f"{p['ndcg@5pct']:>10.4f}{p['ndcg@10pct']:>10.4f}")
    d = results["raw28"]["pooled"]["auc"] - results["ratio14"]["pooled"]["auc"]
    print(f"\nRaw - Ratio AUC delta: {d:+.4f}  "
          f"({'raw wins (replicates paper)' if d > 0 else 'ratios win'})")

    (ART / "step2_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {ART/'step2_results.json'}")


if __name__ == "__main__":
    main()
