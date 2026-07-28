"""
LedgerGuard — FastAPI backend.

Serves the real production model + precomputed OOS artifacts to the Next.js
frontend: risk leaderboard, per-firm SHAP explanations, YoY trends, global
feature importance, fraud case studies, and the text-extension findings.

Run:  uvicorn app:app --reload --port 8000   (from the backend/ directory)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.data import RAW_VARS, load_raw
from ledgerguard.features import build_features, production_feature_cols
from ledgerguard.feature_meta import describe, GROUPS
from ledgerguard.metrics import evaluate

ART = Path(__file__).resolve().parent.parent / "artifacts"
SPARK_VARS = ["sale", "ni", "rect", "invt", "at", "che", "cogs", "ceq"]

app = FastAPI(title="LedgerGuard API", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Store:
    """Loaded once at startup."""
    def __init__(self):
        self.leaderboard = json.loads((ART / "leaderboard.json").read_text())
        self.board_rows = self.leaderboard["rows"]
        self.board_idx = {(r["gvkey"], r["fyear"]): r for r in self.board_rows}
        self.shap_global = json.loads((ART / "shap_global.json").read_text())
        self.cases = json.loads((ART / "case_studies.json").read_text())
        self.text = _safe_load("step4_results.json")
        self.step2 = _safe_load("step2_results.json")
        self.step3 = _safe_load("step3_results.json")
        self.profile = _safe_load("data_profile.json")

        df = load_raw()
        df, eng = build_features(df)
        self.prod = production_feature_cols(eng)
        self.feats = json.loads((ART / "production_features.json").read_text())
        # per-year median imputation for on-demand scoring (serving only)
        from ledgerguard.data import impute_by_year
        df = impute_by_year(df, self.prod, add_flags=True)
        for c in self.feats:
            if c not in df.columns:
                df[c] = 0.0
        self.df = df
        self.by_gvkey = {int(g): d for g, d in df.groupby("gvkey")}

        import xgboost as xgb
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(ART / "production_model.ubj"))
        import shap
        self.explainer = shap.TreeExplainer(self.model)
        self.base_value = float(self.explainer.expected_value)


def _safe_load(name):
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else None


S = None


@app.on_event("startup")
def _startup():
    global S
    S = Store()
    print(f"Loaded {len(S.board_rows)} leaderboard rows, "
          f"{len(S.df)} firm-years, {len(S.feats)} features")


# --------------------------------------------------------------------------
@app.get("/api/summary")
def summary():
    m = S.leaderboard["meta"]
    prof = S.profile or {}
    return {
        "dataset": {
            "n_rows": prof.get("n_rows"), "n_firms": prof.get("n_firms"),
            "fyear_min": prof.get("fyear_min"), "fyear_max": prof.get("fyear_max"),
            "n_fraud": prof.get("n_fraud_firmyears"),
            "base_rate_pct": prof.get("base_rate_pct"),
            "n_aaer": prof.get("n_aaer_cases"),
        },
        "model": {
            "name": "XGBoost (raw + Beneish + Altman + size-normalized)",
            "n_features": len(S.feats),
            "test_years": m["test_years"],
            "pooled_metrics": m["pooled_metrics"],
        },
        "baseline": (S.step2 or {}).get("raw28", {}).get("pooled"),
        "ratio_baseline": (S.step2 or {}).get("ratio14", {}).get("pooled"),
        "n_leaderboard": m["n"], "n_leaderboard_fraud": m["n_fraud"],
    }


@app.get("/api/leaderboard")
def leaderboard(limit: int = Query(100, le=500), offset: int = 0,
                only_fraud: bool = False, min_score: float = 0.0):
    rows = S.board_rows
    if only_fraud:
        rows = [r for r in rows if r["misstate"] == 1]
    if min_score > 0:
        rows = [r for r in rows if r["score"] >= min_score]
    total = len(rows)
    page = rows[offset:offset + limit]
    slim = [{"rank": r["rank"], "gvkey": r["gvkey"], "fyear": r["fyear"],
             "score": r["score"], "misstate": r["misstate"], "p_aaer": r["p_aaer"],
             "pct_rank": r["pct_rank"],
             "top3": [t["name"] for t in r["top_features"][:3]],
             "sale": r["raw"]["sale"], "ni": r["raw"]["ni"], "at": r["raw"]["at"]}
            for r in page]
    return {"total": total, "offset": offset, "limit": limit, "rows": slim}


@app.get("/api/search")
def search(q: str = ""):
    q = q.strip()
    out = []
    if q.isdigit():
        gv = int(q)
        if gv in S.by_gvkey:
            yrs = sorted(int(y) for y in S.by_gvkey[gv]["fyear"].tolist())
            out.append({"gvkey": gv, "years": yrs,
                        "ever_fraud": int(S.by_gvkey[gv]["misstate"].max())})
        # also prefix match
        for gv2 in list(S.by_gvkey)[:0]:
            pass
    else:
        matches = [gv for gv in S.by_gvkey if str(gv).startswith(q)][:20] if q else []
        for gv in matches:
            yrs = sorted(int(y) for y in S.by_gvkey[gv]["fyear"].tolist())
            out.append({"gvkey": gv, "years": yrs,
                        "ever_fraud": int(S.by_gvkey[gv]["misstate"].max())})
    return {"results": out[:20]}


def _score_live(gvkey, fyear):
    sub = S.df[(S.df.gvkey == gvkey) & (S.df.fyear == fyear)]
    if len(sub) == 0:
        return None
    row = sub.iloc[0]
    X = row[S.feats].values.astype(float).reshape(1, -1)
    score = float(S.model.predict_proba(X)[:, 1][0])
    sv = S.explainer.shap_values(X)[0]
    contribs = sorted(
        [(S.feats[j], float(X[0, j]), float(sv[j])) for j in range(len(S.feats))],
        key=lambda x: abs(x[2]), reverse=True)[:10]
    top = []
    for fn, val, s in contribs:
        name, grp, why = describe(fn)
        top.append({"feature": fn, "name": name, "group": grp,
                    "value": round(val, 4), "shap": round(s, 5), "why": why})
    return score, top


@app.get("/api/firm/{gvkey}/{fyear}")
def firm_detail(gvkey: int, fyear: int):
    if gvkey not in S.by_gvkey:
        raise HTTPException(404, "gvkey not found")
    pre = S.board_idx.get((gvkey, fyear))
    if pre:
        score = pre["score"]; top = pre["top_features"]; base = pre["base_value"]
        misstate = pre["misstate"]; p_aaer = pre["p_aaer"]; oos = True
        rank = pre["rank"]; pct = pre["pct_rank"]
    else:
        live = _score_live(gvkey, fyear)
        if live is None:
            raise HTTPException(404, "firm-year not found")
        score, top = live; base = S.base_value; oos = False
        r = S.by_gvkey[gvkey]
        rr = r[r.fyear == fyear]
        misstate = int(rr.misstate.iloc[0]) if len(rr) else 0
        pa = rr.p_aaer.iloc[0] if len(rr) else np.nan
        p_aaer = None if pd.isna(pa) else int(pa)
        rank = pct = None
    # YoY sparklines
    hist = S.by_gvkey[gvkey].sort_values("fyear")
    spark = {v: [{"fyear": int(y), "value": (None if pd.isna(val) else round(float(val), 3))}
                 for y, val in zip(hist.fyear, hist[v])] for v in SPARK_VARS}
    # AAER cross-reference if in case studies
    aaer = next((c for c in S.cases if c.get("p_aaer") == p_aaer), None) if p_aaer else None
    return {
        "gvkey": gvkey, "fyear": fyear, "score": score, "base_value": base,
        "misstate": misstate, "p_aaer": p_aaer, "out_of_sample": oos,
        "rank": rank, "pct_rank": pct, "percentile": (round(100*(1-pct),2) if pct else None),
        "top_features": top, "sparklines": spark,
        "aaer_case": aaer,
        "raw": {v: (None if pd.isna(hist[hist.fyear==fyear][v].iloc[0])
                    else round(float(hist[hist.fyear==fyear][v].iloc[0]), 3))
                for v in SPARK_VARS if len(hist[hist.fyear==fyear])},
    }


@app.get("/api/shap/global")
def shap_global():
    return S.shap_global


@app.get("/api/cases")
def cases():
    return {"cases": S.cases}


@app.get("/api/text-findings")
def text_findings():
    if not S.text:
        return {"available": False}
    return {"available": True, **S.text}


@app.get("/api/groups")
def groups():
    return GROUPS
