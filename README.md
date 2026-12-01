# Who in Kenya is likely to take up insurance?

Only about **6% of Kenyan adults use insurance** other than SHIF/SHA, yet most adults use mobile money. This project builds a propensity model on the **FinAccess 2024 Household Survey** to find the adults most likely to buy micro-insurance. A mobile money provider and an insurer could then target a campaign instead of calling everyone.

**Result:** contacting only adults whose expected value beats the contact cost means reaching **23% of people**. That finds **82% of likely buyers** with **77% fewer calls**. It turns a campaign that barely breaks even when it calls everyone into a clearly profitable one. Scaled with survey weights, about **5.3 million uninsured Kenyan adults** are above break-even.

**Live app:** [kenya-insurance-propensity.streamlit.app](https://kenya-insurance-propensity.streamlit.app/). Describe a Kenyan adult and get their insurance propensity plus a contact or don't-contact decision.

![Profit curve](reports/figures/05_profit_curve.png)

---

## The end-to-end process

| Step | What was done | Where |
|---|---|---|
| 1. Business understanding | Framed as campaign profit in KES. Break-even propensity = 5%. | `src/config.py` |
| 2. Data acquisition | Official FinAccess 2024 public file, verified by SHA-256 fingerprint. Adults 18+, 34 of ~3,800 columns. | `src/data.py` |
| 3. Exploratory analysis | Survey-weighted insurance rates by wealth, product depth and all 47 counties. | notebook §3 |
| 4. Feature engineering | 31 features on demographics, digital behaviour and 14 other products. Insurance-derived summaries excluded to prevent leakage. | `src/features.py` |
| 5. Modelling | Split by survey cluster within each county. Logistic regression baseline → LightGBM → Platt calibration. | `src/models.py` |
| 6. Evaluation | ROC-AUC, lift, gains, calibration, KES profit curve, accuracy by group and a gender fairness audit. | `src/evaluate.py` |
| 7. Explanation | SHAP drivers turned into channel and partner actions. | notebook §7 |
| 8. Deployment | Saved model, Streamlit scorer, and national sizing with survey weights. | `app/` |

Full walkthrough with outputs: **[notebooks/kenya_insurance_propensity.ipynb](notebooks/kenya_insurance_propensity.ipynb)**

---

## What the data shows

| | Insured (survey-weighted) |
|---|---|
| Kenya, all adults (28.1 million represented) | 6.3% |
| Poorest fifth → richest fifth | 1.0% → 16.9% |
| Uses no financial products → uses 5 or more | 0.2% → 13.4% |
| Women → men | 3.8% → 8.9% |
| Highest counties (Nairobi, Kiambu, Murang'a) | 11–12% |
| Lowest counties (Kisumu, Siaya, Meru) | about 1% |

![Insurance by county](reports/figures/02_rate_by_county.png)

## Model results (test set: 2,952 adults in 275 unseen clusters)

| Model | ROC-AUC | ROC-AUC (weighted) | PR-AUC | Brier score |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.888 | 0.893 | 0.387 | 0.038 |
| **LightGBM, calibrated** | **0.899** | **0.901** | **0.396** | **0.038** |

- The top 10% by score are insured at **6.4×** the average rate.
- The top 20% contain **78%** of all insured adults.

| Policy (test set, KES) | Contacts | Insured reached | Profit |
|---|---|---|---|
| Contact everyone | 2,952 | 150 | 1,440 |
| **Contact when propensity × 600 > 30** | **667** | **123** | **53,790** |
| Best possible in hindsight | 652 | 123 | 54,240 |

## Fairness: why the model doesn't use sex

Men are insured at more than twice the rate of women. A model that uses sex learns that gap and pushes women off the contact list.

| | ROC-AUC | Women in top-20% contact list |
|---|---|---|
| Model with sex | 0.909 | 30% |
| **Model without sex (used)** | **0.899** | **46%** |

Women are 59% of adults in the test set. Dropping sex costs 0.01 ROC-AUC and puts far more women on the list. Across urban and rural areas, women and men, and wealth groups, ROC-AUC stays between 0.79 and 0.94:

![AUC by segment](reports/figures/08_auc_by_segment.png)

## What drives propensity

![SHAP summary](reports/figures/07_shap_summary.png)

- **County** is the largest driver. It captures local insurer presence, incomes and formal jobs.
- **Digital readiness** (smartphone, frequent internet use, confidence with apps) strongly raises propensity. Sell in-app to these people first.
- **Formal ties** (bank account, SACCO, NSSF, NHIF) raise propensity. Partner with SACCOs and employers.
- **Livelihood:** employed people and business owners are most likely; casual workers are least likely.

## Limits

- **Look-alike, not response.** FinAccess is a snapshot, so the target is *currently uses insurance*. The model finds people who resemble policyholders. Validate it with an A/B test in a live campaign before scaling.
- **Snapshot in time:** retrain on the next FinAccess round.
- **Illustrative economics:** KES 30 per contact and KES 600 per policy are assumptions. They're editable in `src/config.py`.

---

## Run it

```bash
pip install -r requirements.txt
python -m src.pipeline                 # downloads and verifies data, trains, writes figures and reports/metrics.json
pytest                                 # leakage, fairness, split and profit tests
streamlit run app/streamlit_app.py     # score an individual adult
```

**Deploying the app (Streamlit Community Cloud):** the trained model is committed in `models/`, and `app/requirements.txt` holds the app's pinned dependencies, so the app starts without downloading the survey or retraining. Deploy with main file path `app/streamlit_app.py` and Python 3.13.

The raw survey file is not committed. `src/data.py` downloads it from the official source and checks its fingerprint.

## Project structure

```
├── app/streamlit_app.py       # propensity scorer
├── data/raw/                  # FinAccess 2024 .dta (downloaded, not committed)
├── notebooks/                 # end-to-end walkthrough with outputs
├── reports/figures/           # charts used above
├── reports/metrics.json       # every number in this README
├── src/
│   ├── config.py              # source, assumptions, protected attributes
│   ├── data.py                # download + verify, load adults, cluster split
│   ├── features.py            # leakage-safe features
│   ├── models.py              # baseline, LightGBM, calibration
│   ├── evaluate.py            # model and business metrics
│   ├── plots.py               # figures
│   └── pipeline.py            # runs everything
└── tests/
```

## Data source

Central Bank of Kenya, Kenya National Bureau of Statistics and FSD Kenya (2024). *FinAccess Household Survey 2024, anonymised and weighted public dataset.* https://finaccess.knbs.or.ke/reports-and-datasets

---

Part of a series of customer-intelligence projects by [Christopher Toromo](https://christophertoromo.github.io).
