"""Run the whole project end to end: python -m src.pipeline"""
from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src import config, data, evaluate, features, models, plots


def main() -> dict:
    # Step 2: data
    df = data.load()
    y_all, w_all = df[config.TARGET], df[config.WEIGHT]
    national = float(np.average(y_all, weights=w_all))
    results = {"dataset": {
        "adults_interviewed": len(df),
        "adults_represented_millions": round(float(w_all.sum()) / 1e6, 2),
        "insured_share_weighted": round(national, 4),
        "insured_share_unweighted": round(float(y_all.mean()), 4),
    }}

    # Step 3: exploration (survey-weighted)
    X_all = features.build_features(df)
    eda = X_all.assign(**{config.TARGET: y_all, config.WEIGHT: w_all})
    q = plots.weighted_rate(eda, "wealth_quintile")
    plots.rate_bars(q, "Insurance rises steeply with wealth", "01a_rate_by_wealth.png",
                    order=["Lowest", "Second", "Middle", "Fourth", "Highest"][::-1], national=national)
    eda["products_band"] = pd.cut(X_all["products_held"], [-1, 0, 1, 2, 3, 4, 99],
                                  labels=["0", "1", "2", "3", "4", "5+"])
    p = plots.weighted_rate(eda, "products_band")
    plots.rate_bars(p, "People already using other financial products buy insurance", "01b_rate_by_products_held.png",
                    order=["5+", "4", "3", "2", "1", "0"], national=national)
    c = plots.weighted_rate(eda, "county")
    plots.rate_bars(c, "Insurance use varies widely across Kenya's 47 counties", "02_rate_by_county.png", national=national)
    results["eda"] = {
        "by_wealth_quintile": q["rate"].round(4).to_dict(),
        "top_5_counties": c["rate"].sort_values(ascending=False).head(5).round(4).to_dict(),
        "bottom_5_counties": c["rate"].sort_values().head(5).round(4).to_dict(),
    }

    # Steps 4-5: features and models, split by survey cluster
    train, valid, test = data.cluster_split(df)
    y_tr, y_va, y_te = (d[config.TARGET] for d in (train, valid, test))
    w_te = test[config.WEIGHT]
    X_tr = features.build_features(train)
    X_va = features.align_categories(X_tr, features.build_features(valid))
    X_te = features.align_categories(X_tr, features.build_features(test))

    # The model never sees protected attributes; they stay in X_* for the fairness audit.
    drop = config.PROTECTED
    base = models.train_baseline(X_tr, y_tr, exclude=drop)
    lgbm = models.train_lgbm(X_tr.drop(columns=drop), y_tr, X_va.drop(columns=drop), y_va)
    model = models.CalibratedModel(lgbm, X_va.drop(columns=drop), y_va)
    p_base = models.predict_baseline(base, X_te)
    raw = model.raw_score(X_te.drop(columns=drop))
    p_te = model.predict_proba(X_te.drop(columns=drop))

    # Step 6a: model metrics
    results["split"] = {"train": len(train), "valid": len(valid), "test": len(test),
                        "clusters": {"train": int(train[config.CLUSTER].nunique()),
                                     "valid": int(valid[config.CLUSTER].nunique()),
                                     "test": int(test[config.CLUSTER].nunique())}}
    results["test_metrics"] = {
        "logistic_regression": evaluate.model_metrics(y_te, p_base, w_te),
        "lightgbm_calibrated": evaluate.model_metrics(y_te, p_te, w_te),
        "lightgbm_trees": int(lgbm.best_iteration_),
    }
    lift = evaluate.lift_table(y_te, p_te)
    results["lift"] = {"top_decile_lift": float(lift.loc[1, "lift"]),
                       "top_10pct_capture": float(lift.loc[1, "cum_share_of_conversions"]),
                       "top_20pct_capture": float(lift.loc[2, "cum_share_of_conversions"])}
    plots.lift_bars(lift)
    plots.gains(y_te, p_te, p_base)
    plots.calibration(y_te, raw, p_te)

    # Step 6b: business - contact when p x value > cost
    curve = evaluate.profit_curve(y_te, p_te)
    rule_share = float((p_te * config.VALUE_PER_POLICY_KES > config.COST_PER_CONTACT_KES).mean())
    rule = evaluate.profit_at_share(curve, rule_share)
    everyone = evaluate.profit_at_share(curve, 1.0)
    best = evaluate.profit_at_share(curve, float(curve.loc[curve["profit"].idxmax(), "share_called"]))
    rule["calls_saved_vs_everyone_pct"] = round(100 * (1 - rule["calls"] / everyone["calls"]), 1)
    results["profit_test_kes"] = {
        "assumptions": {"cost_per_contact": config.COST_PER_CONTACT_KES, "value_per_policy": config.VALUE_PER_POLICY_KES},
        "expected_value_rule": rule, "contact_everyone": everyone, "best_in_hindsight": best,
    }
    plots.profit(curve, rule_share, "Contact when score x value > cost")

    # Step 6c: does it work for every group? (fairness / robustness check)
    seg = []
    for col, label in [("urban_rural", None), ("sex", None), ("wealth_quintile", "Wealth: ")]:
        for v in X_te[col].cat.categories:
            m = (X_te[col] == v).to_numpy()
            if m.sum() > 100 and y_te[m].nunique() == 2:
                seg.append({"segment": f"{label or ''}{v}", "roc_auc": roc_auc_score(y_te[m], p_te[m]), "n": int(m.sum())})
    seg = pd.DataFrame(seg).set_index("segment")
    results["auc_by_segment"] = seg["roc_auc"].round(3).to_dict()
    plots.segment_auc(seg.iloc[::-1])

    # Fairness: what would including sex as a feature do?
    lgbm_sex = models.train_lgbm(X_tr, y_tr, X_va, y_va)
    p_sex = lgbm_sex.predict_proba(X_te)[:, 1]
    female = (X_te["sex"] == "Female").to_numpy()

    def female_share_top20(p):
        top = p >= np.quantile(p, 0.8)
        return round(float(female[top].mean()), 3)

    results["fairness_sex"] = {
        "female_share_of_test_adults": round(float(female.mean()), 3),
        "model_without_sex": {"roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
                              "female_share_of_top20pct": female_share_top20(p_te)},
        "model_with_sex": {"roc_auc": round(float(roc_auc_score(y_te, p_sex)), 4),
                           "female_share_of_top20pct": female_share_top20(p_sex)},
    }

    # Step 7: explanation
    sample = X_te.drop(columns=drop).sample(min(2500, len(X_te)), random_state=config.RANDOM_STATE)
    sv = shap.TreeExplainer(lgbm).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    shap.summary_plot(sv, sample, max_display=14, show=False, plot_size=(7, 5.5))
    plt.title("What drives insurance propensity (SHAP, test sample)", loc="left", fontweight="bold", fontsize=11)
    plt.savefig(config.FIG_DIR / "07_shap_summary.png", bbox_inches="tight", dpi=130)
    plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False)
    results["shap_mean_abs_top12"] = imp.head(12).round(4).to_dict()

    # Step 8: national sizing with survey weights, using a model scored on everyone
    p_all = model.predict_proba(features.align_categories(X_tr, X_all).drop(columns=drop))
    uninsured = (y_all == 0).to_numpy()
    prospects = uninsured & (p_all * config.VALUE_PER_POLICY_KES > config.COST_PER_CONTACT_KES)
    results["national_prospects"] = {
        "uninsured_adults_millions": round(float(w_all[uninsured].sum()) / 1e6, 2),
        "prospects_above_break_even_millions": round(float(w_all[prospects].sum()) / 1e6, 2),
        "prospects_share_of_uninsured": round(float(w_all[prospects].sum() / w_all[uninsured].sum()), 4),
        "note": "Scores for training respondents are in-sample; use for sizing only.",
    }

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "category_levels": features.category_levels(X_tr), "dropped": drop},
                config.MODEL_DIR / "insurance_propensity.joblib")
    lift.to_csv(config.ROOT / "reports" / "lift_table_test.csv")
    config.METRICS_FILE.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
