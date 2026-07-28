"""Ranking metrics for extreme class imbalance.

We deliberately DO NOT use plain accuracy. At a 0.66% fraud base rate a model
that predicts "no fraud" for every firm scores 99.34% accuracy while catching
zero fraud. The metrics below judge how well fraud is *ranked* to the top.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def ndcg_at_k(y_true, y_score, k_frac: float) -> float:
    """Normalized Discounted Cumulative Gain over the top k_frac of the list.

    Firm-years are ranked by predicted risk (desc). Relevance is binary
    (fraud=1). k is a fraction of the ranked list, e.g. 0.05 = top 5%.
    NDCG = DCG@k / ideal-DCG@k, so 1.0 means every fraud sits at the very top.
    This mirrors the "auditor only has budget to inspect the top k%" use case.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    k = max(1, int(round(k_frac * n)))

    order = np.argsort(-y_score, kind="mergesort")  # stable
    gains = y_true[order][:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains * discounts))

    n_pos = int(y_true.sum())
    ideal_hits = min(k, n_pos)
    if ideal_hits == 0:
        return 0.0
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_hits + 2))))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(y_true, y_score, k_frac: float) -> float:
    """Fraction of the top k_frac that are truly fraud (auditor hit-rate)."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    k = max(1, int(round(k_frac * len(y_true))))
    order = np.argsort(-y_score, kind="mergesort")
    return float(y_true[order][:k].mean())


def evaluate(y_true, y_score, ks=(0.01, 0.05, 0.10)) -> dict:
    """Return the full metric bundle: AUC + NDCG@k + precision@k."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    out = {"auc": float(roc_auc_score(y_true, y_score)),
           "n": int(len(y_true)), "n_fraud": int(y_true.sum())}
    for kf in ks:
        tag = f"{int(kf*100)}pct"
        out[f"ndcg@{tag}"] = ndcg_at_k(y_true, y_score, kf)
        out[f"prec@{tag}"] = precision_at_k(y_true, y_score, kf)
    return out


def format_metrics(m: dict) -> str:
    return (f"AUC={m['auc']:.4f} | "
            f"NDCG@1%={m['ndcg@1pct']:.4f} NDCG@5%={m['ndcg@5pct']:.4f} "
            f"NDCG@10%={m['ndcg@10pct']:.4f} | "
            f"P@1%={m['prec@1pct']:.4f} P@5%={m['prec@5pct']:.4f} "
            f"(n={m['n']}, fraud={m['n_fraud']})")
