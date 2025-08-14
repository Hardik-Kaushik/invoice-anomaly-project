# 3_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load Model and Historical Data ---
model = joblib.load('models/anomaly_model.joblib')
historical_stats = joblib.load('models/historical_stats.joblib')

# --- Re-create the feature engineering function ---
def create_features(invoice_df, stats_df):
    df_merged = pd.merge(invoice_df, stats_df, on=['supplier', 'item'], how='left')
    df_merged['avg_price'].fillna(df_merged['unit_price'], inplace=True)
    df_merged['std_price'].fillna(0, inplace=True)
    
    df_merged['price_deviation'] = (df_merged['unit_price'] - df_merged['avg_price']) / (df_merged['avg_price'] + 1e-6)
    df_merged['total_mismatch'] = (df_merged['quantity'] * df_merged['unit_price'] - df_merged['total']).abs()
    
    features = df_merged[['quantity', 'unit_price', 'total', 'price_deviation', 'total_mismatch']]
    return features

# --- Streamlit App Interface ---
st.title("Invoice Anomaly Detection System 🧾")
st.write("Enter the details of an invoice to check if it's anomalous. This tool simulates a real-time check in an Accounts Payable process.")

# --- User Input Form in the Sidebar ---
with st.sidebar:
    st.header("Invoice Details")
    supplier = st.selectbox("Supplier", options=sorted(historical_stats['supplier'].unique()))
    
    # Filter items based on selected supplier
    available_items = sorted(historical_stats[historical_stats['supplier'] == supplier]['item'].unique())
    item = st.selectbox("Item", options=available_items)
    
    quantity = st.number_input("Quantity", min_value=1, step=1)
    unit_price = st.number_input("Unit Price (INR)", min_value=0.01)
    total = st.number_input("Total Amount (INR)", min_value=0.01)

# --- Check Button and Prediction Logic ---
if st.button("Check Invoice"):
    # Create a DataFrame from the user's input
    input_data = pd.DataFrame({
        'supplier': [supplier],
        'item': [item],
        'quantity': [quantity],
        'unit_price': [unit_price],
        'total': [total]
    })

    # Engineer features for the input data
    input_features = create_features(input_data, historical_stats)

    # Make prediction
    prediction = model.predict(input_features)
    score = model.decision_function(input_features)

    # Display the result
    st.subheader("Analysis Result")
    if prediction[0] == -1:
        st.error(f"⚠️ **Anomaly Detected!** This invoice is flagged for manual review.")
        st.write(f"**Anomaly Score:** {score[0]:.4f}")
        st.info("A lower score indicates a higher likelihood of being an anomaly.")
    else:
        st.success("✅ **Invoice Approved.** No anomalies were detected.")
        st.write(f"**Anomaly Score:** {score[0]:.4f}")

    st.write("---")
    st.write("### Input Features for Model:")
    st.dataframe(input_features)