
import streamlit as st
import pandas as pd
import pickle
import json
import numpy as np

# Set page config
st.set_page_config(page_title="Customer Spend Predictor", layout="centered")

@st.cache_resource
def load_artifacts():
    # Load Model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)

    # Load Feature Info
    with open('feature_columns.json', 'r') as f:
        feature_info = json.load(f)

    return model, feature_info

try:
    model, feature_info = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Please ensure model.pkl and feature_columns.json are in the repository.")
    st.stop()

st.title("💰 Nata Supermarkets: Customer Spend Prediction")
st.markdown("Enter customer demographics to predict their **Total Lifetime Spend**.")

# --- Input Form ---
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
        age = st.number_input("Age", min_value=18, max_value=100, value=45)
        education = st.selectbox("Education Level", options=list(feature_info['education_mapping'].keys()))

    with col2:
        household_size = st.slider("Household Size (People)", 1, 10, 3)
        recency = st.slider("Days Since Last Purchase (Recency)", 0, 100, 30)

    submit_button = st.form_submit_button(label="Predict Spend")

# --- Prediction Logic ---
if submit_button:
    # Encode Education manually using the saved mapping
    education_code = feature_info['education_mapping'][education]

    # Prepare input array in the exact order used during training
    # Features: ['Income', 'Age', 'Household_Size', 'Recency', 'Education_Code']
    input_data = pd.DataFrame({
        'Income': [income],
        'Age': [age],
        'Household_Size': [household_size],
        'Recency': [recency],
        'Education_Code': [education_code]
    })

    # Predict
    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Total Spend: **${prediction:,.2f}**")

    # Add some business logic interpretation
    if prediction > 1000:
        st.info("🌟 **High Value Customer (Whale)**: Consider sending premium wine offers.")
    elif prediction < 400:
        st.warning("📉 **Low Value Customer**: Target with discount coupons to increase basket size.")
    else:
        st.info("👤 **Average Customer**: Maintain engagement with regular newsletters.")

st.markdown("---")
st.caption("Powered by Random Forest Regressor | Nata Supermarkets MBA Case Study")
