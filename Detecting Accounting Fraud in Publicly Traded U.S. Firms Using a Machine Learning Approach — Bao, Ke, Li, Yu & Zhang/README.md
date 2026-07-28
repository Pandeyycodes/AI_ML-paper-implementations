<div align="center">

# LedgerGuard

### Machine-learning detection of accounting fraud in US public firms

**A faithful replication and modern extension of Bao, Ke, Li, Yu & Zhang (2020, _Journal of Accounting Research_)**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/model-XGBoost-EB5E28)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/UI-Next.js%20+%20TypeScript-000000?logo=nextdotjs&logoColor=white)
![SHAP](https://img.shields.io/badge/explainability-SHAP-8A6320)
![AUC](https://img.shields.io/badge/out--of--sample%20AUC-0.776-34d399)

### 📦 Full source code, commit history, and issues live in the standalone repo → **[github.com/Pandeyycodes/Ledgerprint](https://github.com/Pandeyycodes/Ledgerprint)**

_This folder is a write-up/showcase within the paper-implementations collection; the runnable code is maintained in the Ledgerprint repo above._

</div>

---

## What it does, in one line

LedgerGuard reads a company's financial statements and **ranks every firm-year by the probability its books are being cooked** — then explains each flag and cross-references the riskiest firms against **real SEC enforcement actions**. It's a triage tool: instead of auditing thousands of companies at random, you start with the handful the model is most worried about.

![Overview](docs/screenshots/overview.png)

> **Think of it as a credit score for accounting fraud.** Fraud is rare — about **1 in 151** public firm-years — so no auditor can hand-check everyone. LedgerGuard does the first-pass filter and shows its reasoning.

---

## Table of contents

- [Results at a glance](#results-at-a-glance)
- [The dashboard](#the-dashboard)
- [Why you will never find "accuracy" here](#why-you-will-never-find-accuracy-here)
- [The dataset](#the-dataset-real-numbers)
- [Methodology: the 24-month disclosure gap](#methodology-the-24-month-disclosure-gap)
- [System architecture](#system-architecture)
- [Results in detail](#results-in-detail)
- [Feature engineering](#feature-engineering)
- [Interpretability (SHAP)](#interpretability--shap)
- [Running it](#running-it)
- [API reference](#api-reference)
- [The papers behind the method](#the-papers-behind-the-method)
- [Limitations](#limitations)

---

## Results at a glance

| | |
|---|---|
| **Out-of-sample AUC** | **0.776** — beats the paper's RUSBoost (~0.72); our own RUSBoost replication lands at 0.719, confirming the pipeline |
| **Ranking concentration** | **40%** of confirmed frauds land in the **top 10%** of the risk list (chance would give 10%) — a ~4× lift |
| **Top-ranked real fraud** | A confirmed AAER fraud sits at **rank 7 of 35,166** — never having seen the label |
| **Text extension** | +0.017 AUC from real 10-K language — small, **reported honestly as within noise** |
| **Interpretability** | Full SHAP attribution; every flag is explained in fraud-theory terms |

---

## The dashboard

A dark, editorial, data-dense interface — Bloomberg-terminal aesthetics for a forensic-accounting tool. Tabular monospace numbers, serif headings, and a strict rule: **red / amber / green are reserved only for risk levels, never decoration.** Built with Next.js + TypeScript + Tailwind.

### Risk Leaderboard — the core product

All **35,166** out-of-sample firm-years ranked most-to-least suspicious, with confirmed AAER frauds marked. The strip at the top visualizes exactly where the frauds land in the ranking — the **NDCG@k metric made visual**.

![Risk Leaderboard](docs/screenshots/leaderboard.png)

### Firm detail — "why was this flagged?"

For any firm: a risk gauge, a **SHAP contribution waterfall** (which features pushed risk up in red, down in green), year-over-year sparklines, and — for confirmed frauds — the **real SEC allegation side-by-side with what the model flagged**. Shown here: gvkey 10903 / FY2005, the William W. McGuire (UnitedHealth options-backdating) matter, AAER #2754.

![Firm detail](docs/screenshots/firm-detail.png)

### Fraud case studies — real SEC enforcement vs the model

The top-ranked confirmed frauds, cross-referenced against **live SEC AAER records** (respondent names auto-extracted), showing how highly LedgerGuard ranked each one and the exact features that drove the score.

![Case studies](docs/screenshots/cases.png)

---

## Why you will never find "accuracy" here

At a **0.66%** fraud base rate, a model that predicts **"no fraud" for every firm** scores **99.34% accuracy** — while catching **zero frauds**. Accuracy rewards exactly the wrong behavior, so it is **deliberately absent from every result in this project**.

We report ranking metrics instead — the question an auditor actually asks is _"of the firms I have budget to inspect, how many are real frauds?"_:

- **AUC** — the probability a randomly chosen fraud outranks a randomly chosen non-fraud.
- **NDCG@k** at k = 1% / 5% / 10% — how tightly confirmed frauds cluster at the very **top** of the risk-ranked list, where an auditor actually looks.

---

## The dataset (real numbers)

`data/data_FraudDetection_JAR2020.csv` — the study authors' own released data.

| | |
|---|---:|
| Firm-years | **146,045** |
| Unique firms (`gvkey`) | 18,444 |
| Fiscal years | 1990–2014 |
| Fraud firm-years (`misstate=1`) | 964 |
| Distinct AAER enforcement cases (`p_aaer`) | 412 |
| **Base rate** | **0.66%** (≈ 1 in 151) |

Each AAER case spans a mean of **2.34 firm-years**, so a naive row count triple-counts some frauds — anything case-level keys off `p_aaer`. The **28 raw variables have zero missing values**; the only gaps are in the 14 pre-built change-ratios (undefined in a firm's first observed year), imputed with the **within-fiscal-year median plus a missing-value indicator**.

---

## Methodology: the 24-month disclosure gap

Fraud takes **~24 months on average to surface** (Dyck, Morse & Zingales 2010). So a company committing fraud _right now_ is still labelled "clean" in the data — nobody has caught it yet. Training on those rows poisons the labels.

This is **not our invention** — it's Bao et al.'s own protocol, and we replicate it exactly. To predict a test year **T**, we train only through **T−2** and **discard year T−1 entirely**:

```mermaid
flowchart LR
    A["TRAIN<br/>1990 to T-2<br/>expanding window"] --> B{{"24-MONTH GAP<br/>drop year T-1<br/>labels not yet reliable"}}
    B --> C["TEST<br/>fiscal year T<br/>out-of-sample"]
    classDef train fill:#13233f,stroke:#7aa2f7,color:#cbd5f5,stroke-width:2px
    classDef gap fill:#3a2c10,stroke:#f5a623,color:#f3d29a,stroke-width:2px
    classDef test fill:#0f2e1d,stroke:#34d399,color:#bdf0d5,stroke-width:2px
    class A train
    class B gap
    class C test
```

Every result uses this **expanding-window split with a 2-year gap**. Headline numbers pool out-of-sample predictions over **2003–2008** (the paper's main period; later years are too right-censored — only 4 frauds surface in 2014).

**Why not a random 80/20 split?** Two hidden leaks: (1) it trains on the future to predict the past, and (2) a single fraud spans multiple years, so a random split scatters the same case across train and test. Time-ordering plus the gap closes both.

---

## System architecture

A reproducible Python pipeline writes JSON artifacts; FastAPI serves them; Next.js renders them. Clean separation — the model runs offline, the app just reads.

```mermaid
flowchart LR
    CSV[("data_FraudDetection<br/>_JAR2020.csv<br/>146,045 firm-years")]

    subgraph PIPE ["Python ML pipeline (backend/)"]
        direction TB
        P1["data_profile.py<br/>clean, profile, split"]
        P2["run_step2_baseline.py<br/>RUSBoost: raw vs ratios"]
        P3["run_step3_ablation.py<br/>+ engineered features"]
        P4["run_step4_text.py<br/>EDGAR 10-K text"]
        P5["run_step5_train_explain.py<br/>XGBoost + SHAP + cases"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    EDGAR[("SEC EDGAR<br/>XBRL frames + 10-Ks")]
    ART[("artifacts/<br/>model, leaderboard<br/>SHAP, cases")]
    API["FastAPI<br/>app.py"]
    UI["Next.js + TypeScript<br/>dashboard"]

    CSV --> P1
    EDGAR -. gvkey to CIK match .-> P4
    P5 --> ART --> API --> UI
```

**Repository layout**

```
data/          data_FraudDetection_JAR2020.csv          # source dataset (input)
backend/
  ledgerguard/ data.py . metrics.py . features.py . models.py
               edgar.py . linguistic.py . feature_meta.py
  data_profile.py             Step 1  - profiling + split boundaries
  run_step2_baseline.py       Step 2  - RUSBoost raw vs ratios
  run_step3_ablation.py       Step 3  - engineered-feature ablation
  run_step4_text.py           Step 4  - live EDGAR MD&A extension
  run_step5_train_explain.py  Step 5  - production model + SHAP + cases
  aaer_lookup.py              SEC AAER company cross-reference
  capture_screenshots.py      docs screenshots (Playwright + Edge)
  app.py                      FastAPI backend
artifacts/     computed JSON + production_model.ubj + edgar_cache/
frontend/      Next.js + TypeScript + Tailwind (terminal aesthetic)
docs/          screenshots
```

---

## Results in detail

### Step 2 — Baseline replication (RUSBoost)

Pooled out-of-sample 2003–2008. **Raw variables beat ratios**, replicating the paper's central claim:

| Feature set | AUC | NDCG@5% |
|---|---:|---:|
| **28 raw variables** | **0.719** | 0.091 |
| 14 pre-built ratios | 0.598 | 0.081 |

0.719 essentially matches the paper's published RUSBoost AUC (~0.725) — a clean validation of the whole pipeline before extending anything.

### Step 3 — Engineered features + model upgrade

87 additional fraud-theory features, then a swap to XGBoost:

| Configuration | AUC | NDCG@5% |
|---|---:|---:|
| RUSBoost · 28 raw (paper baseline) | 0.719 | 0.091 |
| RUSBoost · + engineered | 0.749 | 0.135 |
| XGBoost · 28 raw | 0.785 | 0.192 |
| **XGBoost · + engineered (production)** | **0.776** | 0.172 |

**Honest finding, cleanly attributed.** The ~6-point AUC gain over the paper comes almost entirely from **switching RUSBoost → XGBoost** (0.719 → 0.785), not from the engineered features. On the weaker RUSBoost the features clearly help (+0.030 AUC); on the stronger XGBoost they're roughly AUC-neutral but improve top-of-list precision and supply the interpretable signals SHAP needs. The production model is XGBoost on **90 features** (raw + Beneish + Altman + size-normalized).

### Step 4 — Real 10-K text extension (live SEC EDGAR)

The dataset ships only `gvkey`; EDGAR is keyed by `CIK`, with no crosswalk. We resolve identity by **matching each firm's reported Assets + Net Income against the SEC XBRL frames API** (reliable in the 2009–2013 XBRL era), then fetch the real 10-K, slice out Item 7 (MD&A), and compute linguistic features. Final sample: **79 firms** (37 fraud + 42 matched controls).

| Model | AUC |
|---|---:|
| Financial only | 0.748 |
| Financial + 10-K text | 0.765 |

The **+0.017 AUC** lift is small and within CV noise — reported honestly, not overclaimed. The univariate signal is cleaner: fraudulent MD&As are measurably **harder to read** (Fog 18.2 vs 17.8), **more hedged**, and **more uncertain** — consistent with the deception-language literature.

### Step 5 — Interpretability & case studies

Global SHAP (mean |contribution|) by feature family: **raw (2.90) > size-normalized (2.07) > Altman Z (0.76) > Beneish (0.61)** — the engineered fraud-theory features earn real attribution. The model ranks a confirmed AAER fraud at **rank 7 of 35,166**, e.g. AAER #2754 (William W. McGuire, the UnitedHealth options-backdating matter) flagged at the **99.9th risk percentile**.

---

## Feature engineering

All engineered features are grounded in accounting-fraud theory, not arbitrary:

- **Beneish M-Score components** — DSRI, GMI, AQI, SGI, DEPI, TATA, LVGI _(SGAI omitted — no SG&A field)_. The classic earnings-manipulation formula (Beneish 1999).
- **Altman Z-Score** — bankruptcy/distress risk (Altman 1968); distress correlates with fraud incentive.
- **Year-over-year changes** — sudden jumps matter more than absolute levels.
- **Size-normalized ratios** — raw dollar figures ÷ total assets, so firms of different sizes are comparable.
- **Peer-relative z-scores** — how unusual a firm looks versus the same-year cross-section.

---

## Interpretability — SHAP

SHAP (SHapley Additive exPlanations) splits each prediction into **per-feature contributions**, satisfying an exact identity: `base value + Σ contributions = the firm's score`. We run `TreeExplainer` on the trained XGBoost once, offline:

- **Per firm** → the red/green **waterfall** on the firm-detail page (what raised vs lowered this firm's risk).
- **Global** → `mean(|SHAP|)` across all 35,166 firms, aggregated by family for the overview ranking.

Top individual drivers: Gross PP&E / assets, share price, Cash / assets, stock issuance (`sstk`), and retained-earnings / assets (a distress signal).

---

## Running it

**1. Reproduce the pipeline** (each step writes to `artifacts/`):

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap \
            beautifulsoup4 lxml textstat requests fastapi uvicorn
python backend/data_profile.py
python backend/run_step2_baseline.py
python backend/run_step3_ablation.py
python backend/run_step4_text.py          # live SEC EDGAR (cached, resumable)
python backend/run_step5_train_explain.py
```

**2. Backend:**

```bash
cd backend && uvicorn app:app --port 8000
```

**3. Frontend:**

```bash
cd frontend && npm install && npm run dev   # http://localhost:3000
```

The frontend proxies `/api/*` to the backend; set `NEXT_PUBLIC_API_BASE` to override the target (e.g. `http://127.0.0.1:8001`).

**Regenerate the screenshots** in this README (uses your OS-installed Edge, no browser download):

```bash
python backend/capture_screenshots.py       # writes docs/screenshots/*.png
```

---

## API reference

FastAPI serves the precomputed artifacts as JSON.

| Endpoint | Returns |
|---|---|
| `GET /api/summary` | Dataset stats + pooled model/baseline metrics |
| `GET /api/leaderboard?limit&offset&only_fraud` | Ranked firm-years (risk score, status, top drivers) |
| `GET /api/firm/{gvkey}/{fyear}` | Full firm detail: score, SHAP contributions, sparklines, AAER case |
| `GET /api/shap/global` | Global SHAP ranking + by-family totals |
| `GET /api/cases` | Real AAER fraud case studies with SEC cross-reference |
| `GET /api/text-findings` | Financial-only vs financial+text comparison |
| `GET /api/search?q=` | Firm lookup by gvkey |

---

## The papers behind the method

- **Bao, Ke, Li, Yu & Zhang (2020)** — _"Detecting Accounting Fraud in Publicly Traded U.S. Firms Using a Machine Learning Approach,"_ **Journal of Accounting Research** 58(1). The dataset, the RUSBoost baseline, the raw-beats-ratios finding, the AUC/NDCG@k metrics, and the 24-month-gap protocol.
- **Dyck, Morse & Zingales (2010)** — _"Who Blows the Whistle on Corporate Fraud?,"_ **Journal of Finance** 65(6). The empirical basis for the ~24-month detection lag.
- **Beneish (1999)** — the M-Score earnings-manipulation model.
- **Altman (1968)** — the Z-Score distress model.
- **Dechow et al. (2011)** — the financial-ratio (F-Score) approach used as the ratio baseline.

---

## Limitations

- **Data ends fiscal 2014.** Recent-year fraud counts are right-censored by the 24-month disclosure lag (only 4 surface in 2014), so the model cannot be evaluated on recent frauds not yet discovered.
- **Small text sample** — 79 firms, 2009–2013 only (the XBRL era where `gvkey→CIK` resolution via financial matching is reliable). The +0.017 AUC text lift is within noise; treat it as directional.
- **No industry codes.** The dataset ships no SIC; "peer-relative" features use a same-fiscal-year cross-section rather than true industry peers. A SIC-based version is a noted enhancement.
- **AUC ~0.78, not 0.99.** Out-of-sample fraud detection with a proper disclosure gap is genuinely hard; high-0.70s AUC is consistent with the literature. Anything near-perfect on this task is a **data-leakage red flag**, not a triumph.
- **No hyperparameter search.** The models use fixed, sensible settings aligned with the paper, not a tuned grid — validation methodology was prioritized over squeezing out marginal AUC.
- **Metric choice is deliberate.** Accuracy is excluded on purpose (see above), not by oversight.

---

<div align="center">

Data and problem framing: **Bao, Ke, Li, Yu & Zhang (2020, JAR)**. Disclosure-lag rationale: **Dyck, Morse & Zingales (2010)**. Feature theory: **Beneish (1999)**, **Altman (1968)**, **Loughran & McDonald** (financial sentiment lexicon).

_Built as a replication-plus-extension study. Fraud labels are SEC-confirmed AAER cases; predictions are a research artifact, not investment or audit advice._

</div>
