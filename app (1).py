import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------------------------------------------
# Page config
# ---------------------------------------------------
st.set_page_config(
    page_title="60-Day Customer Spend Prediction",
    layout="centered"
)

# ---------------------------------------------------
# Load model and scaler
# ---------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


model, scaler = load_artifacts()

# ---------------------------------------------------
# Title & description
# ---------------------------------------------------
st.title("60-Day Customer Spend Prediction")

st.write(
    "This application predicts how much a customer is likely to spend "
    "in the next 60 days based on recent purchasing behavior."
)

st.divider()

# ---------------------------------------------------
# User inputs
# ---------------------------------------------------
st.subheader("Customer Behavior Inputs")

recency = st.number_input(
    "Recency (days since last purchase)",
    min_value=0,
    max_value=365,
    value=30
)

frequency = st.number_input(
    "Frequency (number of purchases in last 60 days)",
    min_value=0,
    max_value=500,
    value=10
)

total_spend = st.number_input(
    "Total spend in last 60 days",
    min_value=0.0,
    value=5000.0
)

st.divider()

# ---------------------------------------------------
# Predict
# ---------------------------------------------------
if st.button("Predict 60-Day Spend"):
    # Feature engineering (must match training)
    input_df = pd.DataFrame([{
        "Recency": recency,
        "Frequency_log": np.log1p(frequency),
        "Monetary_log": np.log1p(total_spend)
    }])

    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    st.success(
        f"Estimated customer spend in the next 60 days: ₹{prediction:,.2f}"
    )

    st.caption("Prediction generated using the trained machine learning model.")
