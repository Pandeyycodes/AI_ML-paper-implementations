"""
LedgerGuard — Step 5: production model, SHAP interpretability, case studies.

Produces every artifact the FastAPI backend + Next.js frontend consume:
  - production_model.ubj   : XGB trained on 1990-2011 (scores arbitrary firms)
  - leaderboard.json       : honest OOS 2003-2008 scores (per-fold, gap-respecting)
                             + per-firm top SHAP contributions (risk-waterfall)
  - shap_global.json       : global feature ranking (mean|SHAP|) grouped by family
  - case_studies.json      : real AAER fraud cases the model flagged, with why
  - feature_meta.json      : display names for the frontend
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.data import (RAW_VARS, LABEL, HEADLINE_TEST_YEARS,
                              load_raw, make_folds, impute_train_test)
from ledgerguard.features import build_features, production_feature_cols
from ledgerguard.feature_meta import describe, GROUPS
from ledgerguard.metrics import evaluate, format_metrics
from ledgerguard.models import make_xgb

ART = Path(__file__).resolve().parent.parent / "artifacts"
DISPLAY_RAW = ["sale", "ni", "at", "rect", "invt", "che", "cogs", "re"]


def feats_with_flags(train, cols):
    flags = [c + "_isna" for c in cols
             if (c + "_isna") in train.columns and train[c + "_isna"].sum() > 0]
    return cols + flags


def main():
    import shap
    t0 = time.time()
    df = load_raw()
    df, eng = build_features(df)
    prod = production_feature_cols(eng)
    print(f"Production feature set: {len(prod)} features")

    # ---- 1. Honest OOS leaderboard: per-fold gap-respecting scoring + SHAP ----
    board = []
    pooled_t, pooled_s = [], []
    for tr, te, T in make_folds(df, prod, test_years=HEADLINE_TEST_YEARS):
        tr, te = impute_train_test(tr, te, prod)
        feats = feats_with_flags(tr, prod)
        spw = (tr[LABEL] == 0).sum() / max(1, (tr[LABEL] == 1).sum())
        clf = make_xgb(scale_pos_weight=spw)
        clf.fit(tr[feats].values, tr[LABEL].values)
        score = clf.predict_proba(te[feats].values)[:, 1]
        expl = shap.TreeExplainer(clf)
        sv = expl.shap_values(te[feats].values)
        base = float(expl.expected_value)
        pooled_t.append(te[LABEL].values); pooled_s.append(score)
        te = te.reset_index(drop=True)
        for i in range(len(te)):
            contribs = sorted(
                [(feats[j], float(te[feats[j]].iloc[i]), float(sv[i, j]))
                 for j in range(len(feats))],
                key=lambda x: abs(x[2]), reverse=True)[:10]
            top = []
            for fn, val, s in contribs:
                name, grp, why = describe(fn)
                top.append({"feature": fn, "name": name, "group": grp,
                            "value": round(val, 4), "shap": round(s, 5), "why": why})
            board.append({
                "gvkey": int(te.gvkey.iloc[i]), "fyear": int(T),
                "p_aaer": None if pd.isna(te.p_aaer.iloc[i]) else int(te.p_aaer.iloc[i]),
                "misstate": int(te.misstate.iloc[i]),
                "score": round(float(score[i]), 5),
                "base_value": round(base, 5),
                "raw": {k: round(float(te[k].iloc[i]), 3) for k in DISPLAY_RAW},
                "top_features": top,
            })
        print(f"  scored {T}: {len(te)} firms  {format_metrics(evaluate(te[LABEL].values, score))}")

    pooled = evaluate(np.concatenate(pooled_t), np.concatenate(pooled_s))
    print(f"POOLED production model: {format_metrics(pooled)}")

    # rank within the pooled test set
    board.sort(key=lambda r: r["score"], reverse=True)
    n = len(board)
    for rk, r in enumerate(board, 1):
        r["rank"] = rk
        r["pct_rank"] = round(rk / n, 4)
    (ART / "leaderboard.json").write_text(json.dumps({
        "meta": {"n": n, "n_fraud": int(sum(r["misstate"] for r in board)),
                 "test_years": list(HEADLINE_TEST_YEARS), "pooled_metrics": pooled},
        "rows": board}, separators=(",", ":")))
    print(f"  leaderboard.json: {n} rows")

    # ---- 2. Global SHAP importance (production model, trained <=2011) ----
    tr_all = df[(df.fyear >= 1990) & (df.fyear <= 2011)].copy()
    te_all = df[df.fyear.isin(HEADLINE_TEST_YEARS)].copy()
    tr_all, te_all = impute_train_test(tr_all, te_all, prod)
    feats = feats_with_flags(tr_all, prod)
    spw = (tr_all[LABEL] == 0).sum() / max(1, (tr_all[LABEL] == 1).sum())
    prod_clf = make_xgb(scale_pos_weight=spw)
    prod_clf.fit(tr_all[feats].values, tr_all[LABEL].values)
    prod_clf.get_booster().feature_names = feats
    prod_clf.save_model(str(ART / "production_model.ubj"))
    (ART / "production_features.json").write_text(json.dumps(feats))

    expl = shap.TreeExplainer(prod_clf)
    samp = te_all.sample(min(4000, len(te_all)), random_state=0)
    sv = expl.shap_values(samp[feats].values)
    mean_abs = np.abs(sv).mean(axis=0)
    ranking = []
    for j, fn in enumerate(feats):
        name, grp, why = describe(fn)
        ranking.append({"feature": fn, "name": name, "group": grp,
                        "group_label": GROUPS.get(grp, grp),
                        "mean_abs_shap": float(mean_abs[j]), "why": why})
    ranking.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    # aggregate by family
    by_group = {}
    for r in ranking:
        by_group.setdefault(r["group"], 0.0)
        by_group[r["group"]] += r["mean_abs_shap"]
    (ART / "shap_global.json").write_text(json.dumps({
        "features": ranking,
        "by_group": [{"group": g, "label": GROUPS.get(g, g), "total": v}
                     for g, v in sorted(by_group.items(), key=lambda x: -x[1])],
        "base_value": float(expl.expected_value)}, indent=2))
    print(f"  shap_global.json: top feature = {ranking[0]['name']} "
          f"({ranking[0]['mean_abs_shap']:.4f})")

    # ---- 3. Case studies: real AAER frauds the model ranked highly ----
    fraud_rows = [r for r in board if r["misstate"] == 1]
    fraud_rows.sort(key=lambda r: r["rank"])
    cases = []
    seen = set()
    for r in fraud_rows:
        if r["p_aaer"] in seen:
            continue
        seen.add(r["p_aaer"])
        cases.append({
            "gvkey": r["gvkey"], "fyear": r["fyear"], "p_aaer": r["p_aaer"],
            "rank": r["rank"], "pct_rank": r["pct_rank"], "score": r["score"],
            "percentile": round(100 * (1 - r["pct_rank"]), 1),
            "top_features": r["top_features"][:6], "raw": r["raw"],
            "aaer_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany",
        })
        if len(cases) >= 5:
            break
    (ART / "case_studies.json").write_text(json.dumps(cases, indent=2))
    print(f"  case_studies.json: {len(cases)} cases, top-ranked fraud at rank "
          f"{cases[0]['rank']}/{n} (p{cases[0]['percentile']})")

    # feature meta for frontend
    (ART / "feature_meta.json").write_text(json.dumps(
        {f: {"name": describe(f)[0], "group": describe(f)[1], "why": describe(f)[2]}
         for f in feats}, indent=2))
    print(f"\nDone [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
