"""Model factory. RUSBoost is the paper's baseline; XGBoost is used for the
expanded-feature model in later steps."""
from __future__ import annotations

from sklearn.tree import DecisionTreeClassifier


def make_rusboost(n_estimators=500, learning_rate=0.05, max_depth=4, seed=42):
    """RUSBoost = random undersampling + AdaBoost. Matches Bao et al. (2020),
    who use boosted trees on randomly undersampled majority draws each round so
    the 0.66% positives aren't drowned out."""
    from imblearn.ensemble import RUSBoostClassifier

    base = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    return RUSBoostClassifier(
        estimator=base,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        sampling_strategy="auto",   # balance to 1:1 each boosting round
        random_state=seed,
    )


def make_xgb(scale_pos_weight=None, seed=42, n_estimators=400):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight if scale_pos_weight else 1.0,
        eval_metric="auc",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
