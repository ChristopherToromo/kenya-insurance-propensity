"""Report figures. Blue = model, orange = baseline, grey = reference."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src import config

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def weighted_rate(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)
    return pd.DataFrame({
        "rate": g.apply(lambda d: np.average(d[config.TARGET], weights=d[config.WEIGHT]), include_groups=False),
        "n": g.size(),
    })


def rate_bars(t: pd.DataFrame, title: str, fname: str, order=None, national=None, xlabel="Adults with insurance (%), survey-weighted"):
    t = t.loc[order] if order is not None else t.sort_values("rate")
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(t) + 1.2))
    ax.barh(t.index.astype(str), t["rate"] * 100, color=BLUE, height=0.62)
    for i, (r, n) in enumerate(zip(t["rate"], t["n"])):
        ax.text(r * 100 + 0.3, i, f"{r:.1%}  (n={n:,})", va="center", fontsize=7.5, color=INK2)
    if national is not None:
        ax.axvline(national * 100, color=GREY, linestyle="--", linewidth=1)
        ax.text(national * 100, -0.75, f" Kenya average {national:.1%}", color=INK2, fontsize=8, va="center")
        ax.set_ylim(-1.2, len(t) - 0.4)
    ax.set_xlim(0, t["rate"].max() * 100 * 1.35)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def lift_bars(table: pd.DataFrame, fname="03_lift_by_decile.png"):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(table.index, table["conversion_rate"] * 100, color=BLUE, width=0.7)
    for d, r, l in zip(table.index, table["conversion_rate"], table["lift"]):
        if d in (1, 2, 10):
            ax.text(d, r * 100 + 0.6, f"{r:.0%}\n{l:.1f}x", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0, table["conversion_rate"].max() * 100 * 1.3)
    ax.set_xticks(table.index)
    ax.set_xlabel("Propensity decile (1 = highest)")
    ax.set_ylabel("Insured (%)")
    ax.set_title("Insurance rate by propensity decile, test set")
    ax.grid(axis="x", visible=False)
    _save(fig, fname)


def gains(y, p_model, p_base, fname="04_cumulative_gains.png"):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for p, color, label in [(p_model, BLUE, "LightGBM"), (p_base, ORANGE, "Logistic regression")]:
        order = np.argsort(-p)
        cum = np.cumsum(np.asarray(y)[order]) / np.sum(y)
        share = np.arange(1, len(order) + 1) / len(order)
        ax.plot(share * 100, cum * 100, color=color, label=label)
    ax.plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1, label="Random targeting")
    ax.set_xlabel("Adults contacted, highest scores first (%)")
    ax.set_ylabel("Share of insured adults reached (%)")
    ax.set_title("Cumulative gains, test set")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, fname)


def profit(curve: pd.DataFrame, share: float, label: str, fname="05_profit_curve.png"):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(curve["share_called"] * 100, curve["profit"] / 1000, color=BLUE)
    pt = curve.iloc[max(int(round(share * len(curve))) - 1, 0)]
    all_ = curve.iloc[-1]
    ax.scatter([pt.share_called * 100], [pt.profit / 1000], s=45, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"{label}:\ncontact top {share:.0%}, profit KES {pt.profit / 1000:,.0f}k",
                (pt.share_called * 100, pt.profit / 1000), xytext=(10, -120), textcoords="offset points", arrowprops=dict(arrowstyle="-", color=GREY), fontsize=8, color=INK)
    ax.scatter([100], [all_.profit / 1000], s=45, color=GREY, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"Contact everyone\nKES {all_.profit / 1000:,.0f}k", (100, all_.profit / 1000), xytext=(-95, -22),
                textcoords="offset points", fontsize=8, color=INK2)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xlabel("Adults contacted, highest scores first (%)")
    ax.set_ylabel("Campaign profit (KES thousands)")
    ax.set_title(f"Profit curve, test set (KES {config.VALUE_PER_POLICY_KES:.0f} per policy, "
                 f"KES {config.COST_PER_CONTACT_KES:.0f} per contact)")
    ax.set_ylim(-curve["profit"].max() / 1000 * 0.15, curve["profit"].max() / 1000 * 1.12)
    _save(fig, fname)


def calibration(y, raw, calibrated, fname="06_calibration.png"):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Perfect calibration")
    for p, color, label in [(raw, ORANGE, "LightGBM raw score"), (calibrated, BLUE, "After Platt calibration")]:
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", markersize=5, color=color, label=label)
    lim = max(0.05, float(np.max(calibrated)) * 1.05)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual share insured")
    ax.set_title("Calibration on the test set")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, fname)


def segment_auc(table: pd.DataFrame, fname="08_auc_by_segment.png"):
    fig, ax = plt.subplots(figsize=(5.6, 0.38 * len(table) + 1.2))
    ax.barh(table.index, table["roc_auc"], color=BLUE, height=0.6)
    for i, (a, n) in enumerate(zip(table["roc_auc"], table["n"])):
        ax.text(a + 0.005, i, f"{a:.2f}  (n={n:,})", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC on the test set")
    ax.set_title("Model works across groups, not just on average")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)
