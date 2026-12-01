import pandas as pd

from src import config, data, evaluate, features


def _rows():
    base = {
        "county": ["Nairobi City", "Kisumu"], "urban_rural": ["Urban", "Rural"], "sex": ["Male", "Female"],
        "age": [34, 52], "education": ["Tertiary", "Primary"], "marital": ["Married/Living with partner", "Widowed"],
        "wealth_quintile": ["Highest", "Lowest"], "livelihood": ["Employed", "Agriculture"], "household_size": [3, 6],
        "has_id": ["Has ID (National Identity Card (ID),Passport,Alien ID)", "No ID"],
        "financial_literacy": ["All correct", "One correct"], "experienced_shock": ["No", "Yes"],
        "phone_ownership": ["I own a mobile that only I use/Nina simu ambayo ni mimi tu ninaitumia",
                            "I don’t own or use a mobile phone/Sina wala situmii simu ya mkononi"],
        "has_smartphone": [1, None], "internet_frequency": ['Daily/"Kila siku"', 'Never/Situmii"'],
        "app_skill": ["I can manage with ease", "Refused to Answer (DO NOT READ OUT)"],
        "mobile_money": ["Yes", "No"],
    }
    for p in features.PRODUCTS[1:]:
        base[p] = ["Usage", "Non-usage"]
    return pd.DataFrame(base)


def test_no_insurance_derived_columns_used():
    banned = ("insur", "access_strand", "prudential", "health", "fh_score")
    for col in features.CATEGORICAL + features.NUMERIC:
        assert not any(b in col.lower() for b in banned), col


def test_protected_attribute_not_in_model_inputs():
    X = features.build_features(_rows()).drop(columns=config.PROTECTED)
    assert "sex" not in X.columns


def test_product_flags_and_count():
    X = features.build_features(_rows())
    assert X.loc[0, "products_held"] == len(features.PRODUCTS)
    assert X.loc[1, "products_held"] == 0
    assert X.loc[0, "has_id"] == 1 and X.loc[1, "has_id"] == 0


def test_long_labels_shortened_and_refusals_missing():
    X = features.build_features(_rows())
    assert X.loc[0, "phone_ownership"] == "Own phone" and X.loc[1, "phone_ownership"] == "No phone"
    assert X.loc[0, "internet_frequency"] == "Daily"
    assert pd.isna(X.loc[1, "app_skill"])


def test_cluster_split_keeps_clusters_together():
    df = pd.DataFrame({"county": ["A"] * 60 + ["B"] * 40, config.CLUSTER: [i // 5 for i in range(100)],
                       config.TARGET: [0, 1] * 50})
    tr, va, te = data.cluster_split(df)
    sets = [set(x[config.CLUSTER]) for x in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == 100


def test_profit_curve_arithmetic():
    curve = evaluate.profit_curve([1, 0, 1], [0.9, 0.5, 0.1], cost=30, value=600)
    assert curve["profit"].tolist() == [570, 540, 1110]
