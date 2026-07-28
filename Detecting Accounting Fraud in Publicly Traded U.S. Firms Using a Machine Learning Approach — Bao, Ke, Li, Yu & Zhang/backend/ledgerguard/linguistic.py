"""
MD&A linguistic features for the text extension.

Sentiment/uncertainty use Loughran-McDonald-style financial word categories
(the general-purpose Harvard/VADER lexicons misclassify finance terms like
"liability" or "capital"). We embed curated subsets of the LM categories so the
pipeline is self-contained; frequencies are per 1,000 words. Readability is the
Gunning Fog index via `textstat`. Deceptive-writing research (e.g. hedging and
low readability in misleading disclosures) motivates every feature here.
"""
from __future__ import annotations

import re

import textstat

# --- Curated Loughran-McDonald-style category subsets ---------------------
LM_NEGATIVE = {
    "loss", "losses", "adverse", "adversely", "decline", "declined", "declines",
    "decrease", "decreased", "deficit", "deteriorate", "deteriorated", "difficult",
    "difficulties", "doubt", "doubtful", "fail", "failed", "failure", "impair",
    "impaired", "impairment", "litigation", "negative", "negatively", "restated",
    "restatement", "weakness", "weaknesses", "unfavorable", "shortfall",
    "default", "delinquent", "write-off", "writeoff", "downturn", "penalties",
    "termination", "lawsuit", "investigation", "material weakness",
}
LM_POSITIVE = {
    "achieve", "achieved", "achievement", "gain", "gains", "growth", "improve",
    "improved", "improvement", "strong", "strength", "profitable", "profitability",
    "favorable", "success", "successful", "successfully", "opportunity",
    "opportunities", "efficient", "efficiencies", "leading", "innovative",
    "outperform", "exceeded", "record", "robust", "positive",
}
LM_UNCERTAINTY = {
    "approximate", "approximately", "assume", "assumed", "assumption",
    "assumptions", "believe", "believes", "contingency", "contingent", "could",
    "depend", "depends", "estimate", "estimated", "estimates", "fluctuate",
    "fluctuation", "may", "maybe", "might", "possible", "possibly", "predict",
    "probable", "risk", "risks", "uncertain", "uncertainty", "uncertainties",
    "unknown", "unpredictable", "varies", "volatile", "volatility",
}
# hedging / vague qualifiers (a superset overlapping weak-modal + approximators)
HEDGING = {
    "may", "might", "could", "would", "should", "possibly", "perhaps", "appear",
    "appears", "appeared", "seem", "seems", "seemed", "likely", "unlikely",
    "approximately", "roughly", "generally", "typically", "somewhat", "relatively",
    "substantially", "largely", "tend", "tends", "suggest", "suggests", "believe",
    "expect", "anticipate", "estimate", "potential", "potentially", "assume",
}
MODAL_STRONG = {"will", "must", "shall", "always", "never", "clearly",
                "definitely", "certain", "certainly", "highest", "lowest", "best"}

_WORD = re.compile(r"[A-Za-z][A-Za-z\-']+")


def _tokens(text: str):
    return [w.lower() for w in _WORD.findall(text)]


def linguistic_features(mda: str) -> dict:
    """Return per-1,000-word frequencies + readability for one MD&A section."""
    toks = _tokens(mda)
    n = len(toks)
    if n < 100:  # too short to be a real MD&A
        return {"ling_valid": 0, "ling_word_count": n}
    s = set  # noqa
    per_k = 1000.0 / n

    def freq(vocab):
        return sum(1 for w in toks if w in vocab) * per_k

    feats = {
        "ling_valid": 1,
        "ling_word_count": n,
        "ling_fog": float(textstat.gunning_fog(mda)),
        "ling_flesch": float(textstat.flesch_reading_ease(mda)),
        "ling_neg_1k": freq(LM_NEGATIVE),
        "ling_pos_1k": freq(LM_POSITIVE),
        "ling_uncertain_1k": freq(LM_UNCERTAINTY),
        "ling_hedging_1k": freq(HEDGING),
        "ling_modal_strong_1k": freq(MODAL_STRONG),
    }
    # net tone: (pos - neg) normalized; deceptive filings often skew positive
    feats["ling_net_tone"] = (feats["ling_pos_1k"] - feats["ling_neg_1k"])
    # ratio of hedging to assertive language
    feats["ling_hedge_ratio"] = feats["ling_hedging_1k"] / (feats["ling_modal_strong_1k"] + 1.0)
    return feats


LING_COLS = [
    "ling_fog", "ling_flesch", "ling_neg_1k", "ling_pos_1k", "ling_uncertain_1k",
    "ling_hedging_1k", "ling_modal_strong_1k", "ling_net_tone", "ling_hedge_ratio",
    "ling_word_count",
]
