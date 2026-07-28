"""
LedgerGuard — Step 4: real EDGAR 10-K text extension.

Pipeline (all live SEC data, 2009-2013 XBRL era):
  1. Sample = every fraud firm-year 2009-2013 + a size/year-matched non-fraud
     control for each (matched on gvkey/fyear/total-assets).
  2. Resolve gvkey -> CIK by matching dataset Assets+NetIncome against the SEC
     XBRL `frames` API (works because 2009+ filers report structured XBRL).
  3. For each CIK, fetch the real 10-K, slice out Item 7 (MD&A), compute
     linguistic features (Fog, hedging, LM sentiment/uncertainty).
  4. Compare financial-only vs financial+text on this sample (repeated CV AUC/
     NDCG). Reported honestly, small-sample caveats included.

Caches everything to artifacts/edgar_cache so re-runs don't refetch.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.data import RAW_VARS, LABEL, load_raw
from ledgerguard.edgar import (frames, find_10k, fetch_filing_text,
                               html_to_text, extract_mda)
from ledgerguard.linguistic import linguistic_features, LING_COLS
from ledgerguard.metrics import evaluate

ART = Path(__file__).resolve().parent.parent / "artifacts"
CACHE = ART / "edgar_cache"
CACHE.mkdir(parents=True, exist_ok=True)
TEXT_YEARS = list(range(2009, 2014))  # 2009-2013 XBRL era


# ----------------------------------------------------------------------------
def build_sample(df):
    """Fraud firm-years 2009-2013 + one size/year-matched non-fraud control."""
    sub = df[df.fyear.isin(TEXT_YEARS)].copy()
    frauds = sub[sub.misstate == 1].copy()
    rows = []
    used = set()
    for _, fr in frauds.iterrows():
        rows.append(fr)
        peers = sub[(sub.fyear == fr.fyear) & (sub.misstate == 0)
                    & (~sub.gvkey.isin(used))].copy()
        peers["adist"] = (peers["at"] - fr["at"]).abs()
        ctrl = peers.nsmallest(1, "adist")
        if len(ctrl):
            used.add(int(ctrl.iloc[0].gvkey))
            rows.append(ctrl.iloc[0])
    samp = pd.DataFrame(rows).reset_index(drop=True)
    return samp


def get_frames_cached(concept, cy, kind):
    fp = CACHE / f"frames_{concept}_{cy}{kind or 'D'}.json"
    if fp.exists():
        return {int(k): v for k, v in json.loads(fp.read_text()).items()}
    d = frames(concept, cy, kind)
    fp.write_text(json.dumps(d))
    return d


def resolve_ciks(samp):
    """gvkey -> CIK via STRICT dual-signal frame matching.

    A firm-year resolves only if some filer matches BOTH total assets (within
    0.1%) AND net income (within 0.5% of assets) for that calendar year, and
    the match is unique. We then dedupe globally so no CIK is claimed by two
    gvkeys (keep the tightest). This trades recall for precision — a wrong CIK
    would silently attach the wrong 10-K and corrupt the comparison."""
    claims = []  # (gvkey, cik, err)
    for cy in TEXT_YEARS:
        assets = get_frames_cached("Assets", cy, "Q4I")
        ni = get_frames_cached("NetIncomeLoss", cy, "")
        if not assets:
            continue
        ciks = np.array(list(assets.keys()))
        av = np.array([assets[c] for c in ciks])
        niv = np.array([ni.get(c, np.nan) for c in ciks])
        for _, r in samp[samp.fyear == cy].iterrows():
            tgt_a, tgt_ni = r["at"] * 1e6, r["ni"] * 1e6
            if tgt_a <= 0:
                continue
            a_rel = np.abs(av - tgt_a) / tgt_a
            ni_ok = np.abs(niv - tgt_ni) < 0.005 * tgt_a
            cand = np.where((a_rel < 0.001) & ni_ok)[0]
            if len(cand) != 1:      # require a unique dual-signal match
                continue
            i = cand[0]
            err = a_rel[i] + np.abs(niv[i] - tgt_ni) / tgt_a
            claims.append((int(r.gvkey), int(ciks[i]), float(err)))
    # global dedupe: one gvkey<->cik, keep tightest error
    claims.sort(key=lambda t: t[2])
    out, used_cik, used_gv = {}, set(), set()
    for gv, cik, err in claims:
        if cik in used_cik or gv in used_gv:
            continue
        out[gv] = cik
        used_cik.add(cik)
        used_gv.add(gv)
    return out


def _one_firm(gv, fyear, cik):
    hit = find_10k(cik, fyear)
    if not hit:
        return {"ling_valid": 0, "cik": cik, "note": "no_10k"}
    html = fetch_filing_text(cik, hit[0], hit[1])
    mda = extract_mda(html_to_text(html)) if html else ""
    feats = linguistic_features(mda)
    feats["cik"] = cik
    feats["accession"] = hit[0]
    return feats


def fetch_mda_features(samp, gvkey2cik, workers=8):
    """Concurrent 10-K fetch (SEC here is latency-bound; the global rate stays
    <10/s). Incremental thread-safe caching so partial runs are resumable."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_fp = CACHE / "mda_features.json"
    done = json.loads(cache_fp.read_text()) if cache_fp.exists() else {}
    lock = __import__("threading").Lock()

    todo = []
    for _, r in samp.iterrows():
        gv, fy = int(r.gvkey), int(r.fyear)
        cik = gvkey2cik.get(gv)
        key = f"{gv}_{fy}"
        if cik is not None and key not in done:
            todo.append((gv, fy, cik))
    print(f"  fetching {len(todo)} filings ({len(done)} cached) with {workers} workers",
          flush=True)

    def work(t):
        gv, fy, cik = t
        try:
            return f"{gv}_{fy}", gv, fy, _one_firm(gv, fy, cik)
        except Exception as e:  # noqa
            return f"{gv}_{fy}", gv, fy, {"ling_valid": 0, "cik": cik, "note": str(e)[:60]}

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            key, gv, fy, feats = fut.result()
            with lock:
                done[key] = feats
                cache_fp.write_text(json.dumps(done))
            v = feats.get("ling_valid")
            n_ok += int(v == 1)
            print(f"  [{i}/{len(todo)}] {key} cik={feats.get('cik')} "
                  f"valid={v} words={feats.get('ling_word_count')}", flush=True)

    recs = []
    for _, r in samp.iterrows():
        key = f"{int(r.gvkey)}_{int(r.fyear)}"
        if key in done:
            recs.append({**done[key], "gvkey": int(r.gvkey), "fyear": int(r.fyear)})
    print(f"  done: {n_ok} valid MD&A this run", flush=True)
    return pd.DataFrame(recs)


def repeated_cv_auc(X, y, n_repeats=20, seed=0):
    """Small-sample honest evaluation: repeated stratified 5-fold CV, pool
    out-of-fold scores each repeat, average AUC/NDCG. XGBoost classifier."""
    from sklearn.model_selection import StratifiedKFold
    from ledgerguard.models import make_xgb
    aucs, n5 = [], []
    rng = np.random.RandomState(seed)
    for rep in range(n_repeats):
        skf = StratifiedKFold(5, shuffle=True, random_state=rng.randint(1 << 30))
        yt, ys = [], []
        for tr, te in skf.split(X, y):
            spw = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
            clf = make_xgb(scale_pos_weight=spw, n_estimators=200)
            clf.fit(X[tr], y[tr])
            ys.append(clf.predict_proba(X[te])[:, 1]); yt.append(y[te])
        m = evaluate(np.concatenate(yt), np.concatenate(ys), ks=(0.05, 0.10))
        aucs.append(m["auc"]); n5.append(m["ndcg@5pct"])
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
            "ndcg5_mean": float(np.mean(n5))}


def main():
    t0 = time.time()
    df = load_raw()
    samp = build_sample(df)
    print(f"Sample: {len(samp)} firm-years "
          f"({int(samp.misstate.sum())} fraud / {int((samp.misstate==0).sum())} control), "
          f"years {TEXT_YEARS[0]}-{TEXT_YEARS[-1]}")

    print("Resolving gvkey -> CIK via XBRL frames matching...")
    g2c = resolve_ciks(samp)
    (CACHE / "gvkey2cik.json").write_text(json.dumps(g2c))
    res_fr = samp[samp.gvkey.isin(g2c) & (samp.misstate == 1)]
    res_ct = samp[samp.gvkey.isin(g2c) & (samp.misstate == 0)]
    print(f"  resolved {len(g2c)} CIKs "
          f"({len(res_fr)} fraud, {len(res_ct)} control)")

    print("Fetching 10-Ks + extracting MD&A...")
    mda = fetch_mda_features(samp, g2c)
    mda = mda[mda.ling_valid == 1].drop_duplicates(["gvkey", "fyear"])
    print(f"  valid MD&A extracted: {len(mda)}")

    merged = samp.merge(mda[["gvkey", "fyear"] + LING_COLS], on=["gvkey", "fyear"])
    print(f"  final modeling sample: {len(merged)} "
          f"({int(merged.misstate.sum())} fraud)")
    merged.to_csv(ART / "step4_text_sample.csv", index=False)

    y = merged[LABEL].values.astype(int)
    Xfin = merged[RAW_VARS].fillna(merged[RAW_VARS].median()).values
    Xtxt = merged[LING_COLS].fillna(merged[LING_COLS].median()).values
    Xboth = np.hstack([Xfin, Xtxt])

    print("\n=== Financial-only vs Financial+Text (repeated 5-fold CV) ===")
    fin = repeated_cv_auc(Xfin, y)
    both = repeated_cv_auc(Xboth, y)
    print(f"  financial-only : AUC {fin['auc_mean']:.3f} +/- {fin['auc_std']:.3f}"
          f"  NDCG@5% {fin['ndcg5_mean']:.3f}")
    print(f"  financial+text : AUC {both['auc_mean']:.3f} +/- {both['auc_std']:.3f}"
          f"  NDCG@5% {both['ndcg5_mean']:.3f}")
    print(f"  text lift (AUC): {both['auc_mean']-fin['auc_mean']:+.3f}")

    # univariate: which text features differ fraud vs non-fraud?
    print("\n=== MD&A feature means (fraud vs control) ===")
    diffs = []
    for c in LING_COLS:
        fr = merged.loc[merged.misstate == 1, c].mean()
        ct = merged.loc[merged.misstate == 0, c].mean()
        diffs.append((c, fr, ct, fr - ct))
        print(f"  {c:22s} fraud={fr:9.3f}  control={ct:9.3f}  diff={fr-ct:+.3f}")

    result = {"n_sample": len(merged), "n_fraud": int(merged.misstate.sum()),
              "financial_only": fin, "financial_text": both,
              "feature_means": {c: {"fraud": fr, "control": ct} for c, fr, ct, _ in diffs}}
    (ART / "step4_results.json").write_text(json.dumps(result, indent=2))
    print(f"\nSaved -> {ART/'step4_results.json'}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
