import streamlit as st
import pandas as pd
import os
import tensorflow as tf
import joblib

## App Config

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered"
)

st.title("📊 Customer Churn Prediction (ANN)")
st.markdown(
    "Predict whether a customer is likely to **churn** using a trained **Artificial Neural Network**."
)

## Load Model & Artifacts (Cached)

@st.cache_resource
def load_artifacts():
    # Get current file directory
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Build absolute paths
    model_path = os.path.join(BASE_DIR, "churn_ann_model.h5")
    scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
    label_encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")
    subscription_encoder_path = os.path.join(BASE_DIR, "subscription_encoder.pkl")
    contract_encoder_path = os.path.join(BASE_DIR, "contract_encoder.pkl")

    # Load artifacts
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(label_encoder_path)                 # Gender
    subscription_encoder = joblib.load(subscription_encoder_path)   # Subscription Type
    contract_encoder = joblib.load(contract_encoder_path)           # Contract Length

    return model, scaler, label_encoder, subscription_encoder, contract_encoder


model, scaler, label_encoder, subscription_encoder, contract_encoder = load_artifacts()

## Sidebar – Customer Input Form

st.sidebar.header("🧾 Customer Details")

age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=34)

gender = st.sidebar.selectbox(
    "Gender",
    options=list(label_encoder.classes_)
)

tenure = st.sidebar.number_input("Tenure (months)", min_value=0, max_value=120, value=6)

usage_frequency = st.sidebar.number_input(
    "Usage Frequency", min_value=0, max_value=100, value=18
)

support_calls = st.sidebar.number_input(
    "Support Calls", min_value=0, max_value=50, value=4
)

payment_delay = st.sidebar.number_input(
    "Payment Delay (times)", min_value=0, max_value=30, value=1
)

subscription_type = st.sidebar.selectbox(
    "Subscription Type",
    options=subscription_encoder.categories_[0]
)

contract_length = st.sidebar.selectbox(
    "Contract Length",
    options=contract_encoder.categories_[0]
)

total_spend = st.sidebar.number_input(
    "Total Spend", min_value=0.0, value=1240.75
)

last_interaction = st.sidebar.number_input(
    "Last Interaction (days ago)", min_value=0, max_value=365, value=12
)

## Create Input DataFrame

input_df = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Tenure": tenure,
    "Usage Frequency": usage_frequency,
    "Support Calls": support_calls,
    "Payment Delay": payment_delay,
    "Subscription Type": subscription_type,
    "Contract Length": contract_length,
    "Total Spend": total_spend,
    "Last Interaction": last_interaction
}])

## Safe Encoding

# Gender → LabelEncoder (1D)
if input_df["Gender"].dtype == "object":
    input_df["Gender"] = label_encoder.transform(input_df["Gender"])

# Subscription Type → OrdinalEncoder (2D)
if input_df["Subscription Type"].dtype == "object":
    input_df["Subscription Type"] = subscription_encoder.transform(
        input_df[["Subscription Type"]]
    )

# Contract Length → OrdinalEncoder (2D)
if input_df["Contract Length"].dtype == "object":
    input_df["Contract Length"] = contract_encoder.transform(
        input_df[["Contract Length"]]
    )

# Feature Scaling
scaled_input = scaler.transform(input_df)

## Prediction

if st.button("🔮 Predict Churn"):

    churn_prob = model.predict(scaled_input)[0][0]

    THRESHOLD = 0.35  # recall-focused business threshold
    churn_pred = churn_prob > THRESHOLD

    st.subheader("📌 Prediction Result")

    st.metric(
        label="Churn Probability",
        value=f"{churn_prob:.2%}"
    )

    if churn_pred:
        st.error("⚠️ High Risk of Churn – Retention Action Recommended")
    else:
        st.success("✅ Low Risk of Churn – Customer Likely to Stay")

with st.expander("ℹ️ How this prediction works"):
    st.write("""
    - This app uses a trained **Artificial Neural Network (ANN)**.
    - Categorical variables are encoded using saved encoders from training.
    - Numerical features are scaled using the same scaler.
    - The decision threshold is tuned for **high recall** to catch churners early.
    """)

