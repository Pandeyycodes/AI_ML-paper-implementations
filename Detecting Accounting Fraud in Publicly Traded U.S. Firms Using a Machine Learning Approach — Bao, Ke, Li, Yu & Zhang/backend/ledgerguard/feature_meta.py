"""Human-readable names + one-line rationales for every feature, grouped by
family. Used by SHAP output and the frontend so a viewer sees 'Days Sales in
Receivables Index', not 'b_DSRI'."""

GROUPS = {
    "raw": "Raw accounting item",
    "beneish": "Beneish M-Score",
    "altman": "Altman Z-Score",
    "sizenorm": "Size-normalized (÷ assets)",
    "yoy": "Year-over-year change",
    "peerz": "Peer-relative z-score",
    "text": "MD&A linguistic",
    "flag": "Missing-value flag",
}

META = {
    # raw (subset with fraud-relevant descriptions; others fall back to generic)
    "rect": ("Receivables", "raw", "Trade receivables — inflated to fake sales"),
    "invt": ("Inventory", "raw", "Inventory — overstated to lift assets/margin"),
    "sale": ("Sales", "raw", "Revenue — the most common manipulation target"),
    "cogs": ("Cost of goods sold", "raw", "COGS — understated to inflate margin"),
    "ni": ("Net income", "raw", "Bottom-line earnings"),
    "ib": ("Income before extraordinary", "raw", "Core earnings"),
    "at": ("Total assets", "raw", "Firm size / scaling base"),
    "act": ("Current assets", "raw", "Short-term assets"),
    "lct": ("Current liabilities", "raw", "Short-term obligations"),
    "che": ("Cash & equivalents", "raw", "Liquidity"),
    "ppegt": ("Gross PP&E", "raw", "Fixed assets"),
    "re": ("Retained earnings", "raw", "Cumulative profits"),
    "ceq": ("Common equity", "raw", "Book equity"),
    "lt": ("Total liabilities", "raw", "Total debt + payables"),
    "dltt": ("Long-term debt", "raw", "Leverage"),
    "dlc": ("Debt in current liabilities", "raw", "Short-term debt"),
    "ap": ("Accounts payable", "raw", "Trade payables"),
    "xint": ("Interest expense", "raw", "Cost of debt"),
    "dp": ("Depreciation & amort.", "raw", "Non-cash expense"),
    "prcc_f": ("Share price (FY close)", "raw", "Market valuation"),
    "csho": ("Shares outstanding", "raw", "Share count"),
    # Beneish
    "b_DSRI": ("Days Sales in Receivables Index", "beneish", "Receivables growing faster than sales → revenue inflation"),
    "b_GMI": ("Gross Margin Index", "beneish", "Deteriorating margin → incentive to manipulate"),
    "b_AQI": ("Asset Quality Index", "beneish", "Rising soft/intangible assets → capitalized costs"),
    "b_SGI": ("Sales Growth Index", "beneish", "High growth pressures managers to sustain it"),
    "b_DEPI": ("Depreciation Index", "beneish", "Slowing depreciation → income inflation"),
    "b_TATA": ("Total Accruals to Assets", "beneish", "High accruals → earnings not backed by cash"),
    "b_LVGI": ("Leverage Index", "beneish", "Rising leverage → debt-covenant pressure"),
    "b_Mscore": ("Beneish M-Score", "beneish", "Composite manipulation probability score"),
    # Altman
    "z_X1": ("Working capital / assets", "altman", "Liquidity component of Z"),
    "z_X2": ("Retained earnings / assets", "altman", "Cumulative profitability"),
    "z_X3": ("EBIT / assets", "altman", "Operating productivity"),
    "z_X4": ("Mkt equity / liabilities", "altman", "Solvency buffer"),
    "z_X5": ("Asset turnover", "altman", "Sales-generating efficiency"),
    "z_score": ("Altman Z-Score", "altman", "Distress score — low Z raises fraud incentive"),
    # text
    "ling_fog": ("Fog readability index", "text", "Higher = harder to read; obfuscation signal"),
    "ling_flesch": ("Flesch reading ease", "text", "Lower = more complex prose"),
    "ling_neg_1k": ("Negative words /1k", "text", "LM negative financial tone"),
    "ling_pos_1k": ("Positive words /1k", "text", "LM positive tone; overuse can mask problems"),
    "ling_uncertain_1k": ("Uncertainty words /1k", "text", "Hedged, uncertain language"),
    "ling_hedging_1k": ("Hedging words /1k", "text", "Vague qualifiers — deception marker"),
    "ling_modal_strong_1k": ("Strong modal words /1k", "text", "Assertive certainty language"),
    "ling_net_tone": ("Net tone (pos−neg)", "text", "Overall sentiment polarity"),
    "ling_hedge_ratio": ("Hedge / assertive ratio", "text", "Balance of vague vs firm language"),
    "ling_word_count": ("MD&A length (words)", "text", "Disclosure verbosity"),
}


def describe(feat: str):
    base = feat[:-5] if feat.endswith("_isna") else feat
    if base in META:
        name, grp, why = META[base]
        if feat.endswith("_isna"):
            return (f"{name} (missing?)", "flag", "Value was originally missing (e.g. first firm-year)")
        return name, grp, why
    if base.startswith("sn_"):
        raw = base[3:]
        nm = META.get(raw, (raw, "", ""))[0]
        return (f"{nm} / assets", "sizenorm", "Scaled by total assets for cross-firm comparability")
    if base.startswith("yoy_"):
        raw = base[4:]
        nm = META.get(raw, (raw, "", ""))[0]
        return (f"Δ {nm} YoY", "yoy", "Year-over-year change; sudden jumps flag risk")
    if base.startswith("pz_"):
        return (f"{base[3:]} vs peers", "peerz", "Standardized against same-year peers")
    return base, "raw", ""
