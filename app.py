import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(page_title="Smart Fraud Detection System", layout="wide")

st.title("🏦 Smart Credit Card Fraud Detection System")
st.markdown("### Enter Transaction Details in Sidebar 👈")

# ---------------- LOAD MODEL (FROM models FOLDER) ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "realistic_fraud_model.pkl")

model = joblib.load(model_path)

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("Transaction Details")

amount = st.sidebar.number_input(
    "Transaction Amount (₹)",
    min_value=100,
    max_value=100000,
    value=5000
)

location_risk = st.sidebar.slider(
    "Location Risk Score (0-10)",
    0, 10, 3
)

device = st.sidebar.selectbox(
    "Device Type",
    ["Mobile", "Laptop", "ATM"]
)

international = st.sidebar.selectbox(
    "International Transaction?",
    ["No", "Yes"]
)

attempts = st.sidebar.selectbox(
    "Multiple Attempts?",
    ["No", "Yes"]
)

night = st.sidebar.selectbox(
    "Night Transaction?",
    ["No", "Yes"]
)

# ---------------- CONVERT INPUTS ----------------
device_map = {"Mobile": 0, "Laptop": 1, "ATM": 2}
device = device_map[device]

international = 1 if international == "Yes" else 0
attempts = 1 if attempts == "Yes" else 0
night = 1 if night == "Yes" else 0

# ---------------- PREDICTION ----------------
if st.sidebar.button("🔍 Predict Fraud"):

    input_data = np.array([[amount, location_risk, device, international, attempts, night]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("🔎 Prediction Result")

    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Transaction is Safe.")

    # ---------------- PROBABILITY CHART ----------------
    st.subheader("📊 Fraud Probability Distribution")

    fig, ax = plt.subplots()
    labels = ["Safe", "Fraud"]
    ax.pie(probability, labels=labels, autopct="%1.1f%%")
    st.pyplot(fig)

    st.info(f"Fraud Probability: {round(probability[1]*100,2)}%")