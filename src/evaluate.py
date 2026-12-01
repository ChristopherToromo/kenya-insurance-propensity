"""Step 6 - Evaluation in model terms (AUC, calibration) and business terms (lift, profit)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config


def model_metrics(y, p, w=None) -> dict:
    """Unweighted metrics, plus survey-weighted ROC-AUC when weights are given."""
    out = {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }
    if w is not None:
        out["roc_auc_weighted"] = round(float(roc_auc_score(y, p, sample_weight=w)), 4)
    return out


def lift_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Customers sorted by score and cut into deciles (1 = highest scores)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * bins // len(df)) + 1
    base = df["y"].mean()
    t = df.groupby("decile").agg(customers=("y", "size"), conversions=("y", "sum"), avg_score=("p", "mean"))
    t["conversion_rate"] = t["conversions"] / t["customers"]
    t["lift"] = t["conversion_rate"] / base
    t["cum_share_of_conversions"] = t["conversions"].cumsum() / t["conversions"].sum()
    return t.round(3)


def profit_curve(y, p, cost=config.COST_PER_CONTACT_KES, value=config.VALUE_PER_POLICY_KES) -> pd.DataFrame:
    """Profit from contacting the top k people by score, for every k (sample counts)."""
    order = np.argsort(-np.asarray(p))
    y_sorted = np.asarray(y)[order]
    k = np.arange(1, len(y_sorted) + 1)
    conversions = np.cumsum(y_sorted)
    profit = conversions * value - k * cost
    return pd.DataFrame({
        "share_called": k / len(k),
        "calls": k,
        "conversions": conversions,
        "profit": profit,
    })


def profit_at_share(curve: pd.DataFrame, share: float) -> dict:
    row = curve.iloc[max(int(round(share * len(curve))) - 1, 0)]
    return {
        "share_called": round(float(share), 3),
        "calls": int(row.calls),
        "conversions": int(row.conversions),
        "share_of_all_conversions": round(float(row.conversions / curve.conversions.iloc[-1]), 3),
        "profit": round(float(row.profit), 1),
    }
