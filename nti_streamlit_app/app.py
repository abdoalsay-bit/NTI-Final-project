from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="NTI Final Project", layout="wide")


@st.cache_resource
def load_model(name):
    return joblib.load(BASE / "models" / name)


@st.cache_data
def load_data(name):
    return pd.read_csv(BASE / "data" / name)


def fill(values):
    """Button callback: put an example into the input widgets."""
    for key, value in values.items():
        st.session_state[key] = value


# ---------------------------------------------------------------- Breast cancer
def breast_cancer_tab():
    model = load_model("breast_cancer_model.pkl")
    data = load_data("breast_cancer.csv")
    features = list(model.feature_names_in_)

    def example(rows):
        return {f"bc_{f}": float(rows[f].median()) for f in features}

    for key, value in example(data).items():
        st.session_state.setdefault(key, value)

    st.write("Enter the tumor measurements, or load a typical case, then select Predict.")
    left, right, _ = st.columns([1, 1, 3])
    left.button("Load benign example", on_click=fill,
                args=(example(data[data["diagnosis"] == "B"]),))
    right.button("Load malignant example", on_click=fill,
                 args=(example(data[data["diagnosis"] == "M"]),))

    with st.form("bc_form"):
        groups = [("Mean values", "_mean"), ("Standard error", "_se"), ("Worst values", "_worst")]
        for column, (title, suffix) in zip(st.columns(3), groups):
            column.subheader(title)
            for f in features:
                if f.endswith(suffix):
                    label = f.removesuffix(suffix).replace("_", " ").capitalize()
                    column.number_input(label, min_value=0.0, step=0.001,
                                        format="%.5f", key=f"bc_{f}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([{f: st.session_state[f"bc_{f}"] for f in features}])
        probability = model.predict_proba(row)[0, 1]
        if model.predict(row)[0] == 1:
            st.error("Result: Malignant")
        else:
            st.success("Result: Benign")
        st.metric("Probability of malignant", f"{probability:.1%}")

    st.caption("Educational project only. This is not a medical diagnosis.")


# ---------------------------------------------------------------- Spam
def spam_tab():
    model = load_model("spam_classifier_model.pkl")
    st.session_state.setdefault("sms", "")

    st.write("Type an English SMS message, then select Predict.")
    left, right, _ = st.columns([1, 1, 3])
    left.button("Load spam example", on_click=fill, args=(
        {"sms": "Congratulations! You have won a free $1000 prize. Call now to claim."},))
    right.button("Load normal example", on_click=fill, args=(
        {"sms": "Are we still meeting for lunch tomorrow?"},))

    with st.form("spam_form"):
        message = st.text_area("Message", key="sms", height=150)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        if not message.strip():
            st.warning("The message is empty. Type a message and select Predict.")
            return
        probability = model.predict_proba([message])[0, 1]
        if model.predict([message])[0] == 1:
            st.error("Result: Spam")
        else:
            st.success("Result: Ham (not spam)")
        st.metric("Probability of spam", f"{probability:.1%}")


# ---------------------------------------------------------------- Countries
COUNTRY_FIELDS = {
    "child_mort": "Child mortality (per 1000 births)",
    "exports": "Exports (% of GDP per capita)",
    "health": "Health spending (% of GDP per capita)",
    "imports": "Imports (% of GDP per capita)",
    "income": "Net income per person",
    "inflation": "Inflation (% per year)",
    "life_expec": "Life expectancy (years)",
    "total_fer": "Fertility (children per woman)",
    "gdpp": "GDP per capita",
}


def country_tab():
    saved = load_model("country_cluster_model.pkl")
    pipeline, names, features = saved["pipeline"], saved["names"], saved["features"]
    data = load_data("Country-data.csv")

    def values_of(country):
        row = data.loc[data["country"] == country].iloc[0]
        return {f"co_{f}": float(row[f]) for f in features}

    for key, value in values_of("Egypt").items():
        st.session_state.setdefault(key, value)

    def on_country_change():
        fill(values_of(st.session_state["country"]))

    st.write("Pick a country or edit its indicators, then select Predict.")
    countries = data["country"].tolist()
    st.selectbox("Start from a country", countries, index=countries.index("Egypt"),
                 key="country", on_change=on_country_change)

    with st.form("country_form"):
        columns = st.columns(3)
        for i, f in enumerate(features):
            columns[i % 3].number_input(COUNTRY_FIELDS[f], step=0.1, format="%.2f", key=f"co_{f}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([{f: st.session_state[f"co_{f}"] for f in features}])
        group = names[int(pipeline.predict(row)[0])]
        show = {"Developed": st.success, "Developing": st.info, "Needs aid": st.error}[group]
        show(f"Result: {group}")

        groups = [names[int(label)] for label in pipeline.predict(data[features])]
        averages = data[features].groupby(groups).mean().T
        averages.insert(0, "Your input", row.iloc[0])
        st.write("Your input compared with the average of each group:")
        st.dataframe(averages.rename(index=COUNTRY_FIELDS).round(2))


# ---------------------------------------------------------------- Page
st.title("NTI Final Project")

tab_cancer, tab_spam, tab_country = st.tabs(
    ["Breast Cancer", "Spam Detection", "Country Clustering"])
with tab_cancer:
    breast_cancer_tab()
with tab_spam:
    spam_tab()
with tab_country:
    country_tab()
