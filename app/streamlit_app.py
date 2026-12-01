"""Insurance propensity scorer for a Kenyan adult.

Run: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, features  # noqa: E402

st.set_page_config(page_title="Kenya insurance propensity", layout="centered")


@st.cache_resource
def load_model():
    path = config.MODEL_DIR / "insurance_propensity.joblib"
    if not path.exists():
        from src import pipeline
        with st.spinner("Training the model for the first time..."):
            pipeline.main()
    return joblib.load(path)


bundle = load_model()


def pick(col, default):
    opts = bundle["category_levels"][col]
    return opts.index(default) if default in opts else 0

model, levels = bundle["model"], bundle["category_levels"]

st.title("Who is likely to take up insurance?")
st.write("Describe an adult and get their chance of using insurance (excluding NHIF), "
         "based on the FinAccess 2024 household survey. Use it to decide who a "
         "micro-insurance campaign should contact.")

c1, c2 = st.columns(2)
row = {
    "county": c1.selectbox("County", levels["county"], index=levels["county"].index("Nairobi City")),
    "urban_rural": c2.selectbox("Area", levels["urban_rural"], index=pick("urban_rural", "Urban")),
    "age": c1.number_input("Age", 18, 100, 32),
    "household_size": c2.number_input("Household size", 1, 20, 4),
    "education": c1.selectbox("Education", levels["education"], index=levels["education"].index("Secondary")),
    "marital": c2.selectbox("Marital status", levels["marital"], index=pick("marital", "Married/Living with partner")),
    "wealth_quintile": c1.selectbox("Wealth quintile", levels["wealth_quintile"], index=pick("wealth_quintile", "Middle")),
    "livelihood": c2.selectbox("Main livelihood", levels["livelihood"], index=pick("livelihood", "Employed")),
    "financial_literacy": c1.selectbox("Financial literacy quiz", levels["financial_literacy"], index=pick("financial_literacy", "Two correct")),
    "phone_ownership": c2.selectbox("Phone", levels["phone_ownership"], index=pick("phone_ownership", "Own phone")),
    "internet_frequency": c1.selectbox("Internet use", levels["internet_frequency"], index=pick("internet_frequency", "Weekly")),
    "app_skill": c2.selectbox("Using apps for services", levels["app_skill"], index=pick("app_skill", "I can manage")),
    "sex": "Female",  # not used by the model; required by the feature table
}
st.subheader("Products already used")
cols = st.columns(3)
labels = {
    "mobile_money": "Mobile money", "mobile_banking": "Mobile banking (M-Shwari, KCB M-Pesa)",
    "commercial_bank": "Commercial bank", "sacco": "SACCO", "chama": "Chama / informal group",
    "formal_digital_savings": "Formal digital savings", "fuliza": "Fuliza", "hustler_fund": "Hustler Fund",
    "digital_app_loan": "Loan app", "microfinance": "Microfinance", "nhif": "NHIF/SHA", "nssf": "NSSF",
    "private_pension": "Private pension", "investments": "Investments",
}
for i, (k, lab) in enumerate(labels.items()):
    row[k] = "Usage" if cols[i % 3].checkbox(lab, value=k == "mobile_money") else "Non-usage"
row["mobile_money"] = "Yes" if row["mobile_money"] == "Usage" else "No"
row["has_id"] = "Has ID (National Identity Card (ID),Passport,Alien ID)"
row["experienced_shock"] = "Yes" if st.checkbox("Experienced a financial shock in the last 12 months") else "No"
row["has_smartphone"] = 1 if st.checkbox("Has a smartphone", value=True) else 0

X = features.align_categories(levels, features.build_features(pd.DataFrame([row]))).drop(columns=bundle["dropped"])
p = float(model.predict_proba(X)[0])
break_even = config.COST_PER_CONTACT_KES / config.VALUE_PER_POLICY_KES

st.divider()
m1, m2 = st.columns(2)
m1.metric("Chance of using insurance", f"{p:.1%}")
m2.metric("Break-even for a contact", f"{break_even:.1%}")
if p > break_even:
    st.success("Contact: expected value of an offer beats the cost of reaching this person.")
else:
    st.info("Don't contact for now: below break-even at current cost and value assumptions.")
st.caption("Sex is deliberately not used by the model. Assumptions: KES "
           f"{config.COST_PER_CONTACT_KES:.0f} per contact, KES {config.VALUE_PER_POLICY_KES:.0f} value per policy.")
