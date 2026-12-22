import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor")

@st.cache_resource          # load the model only once
def load():
    return joblib.load("churn_model.joblib")

bundle = load()
st.title("Customer Churn Predictor")

values = {}
values["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
values["MonthlyCharges"] = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
values["TotalCharges"] = st.number_input("Total charges", 0.0, 10000.0, 840.0)
for col, options in bundle["options"].items():
    values[col] = st.selectbox(col, options)

if st.button("Predict"):
    row = pd.DataFrame([values])[bundle["columns"]]
    p = bundle["model"].predict_proba(row)[0, 1]
    st.metric("Churn probability", f"{p:.0%}")
    if p >= bundle["threshold"]:
        st.error("High risk: consider a retention offer.")
    else:
        st.success("Low risk.")
