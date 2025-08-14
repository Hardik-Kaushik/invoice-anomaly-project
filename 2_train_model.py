# 2_train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# --- Load Data ---
df = pd.read_csv('data/historical_invoices.csv')

# --- Feature Engineering ---
# 1. Calculate historical stats for price checks
historical_stats = df.groupby(['supplier', 'item'])['unit_price'].agg(['mean', 'std']).reset_index()
historical_stats.rename(columns={'mean': 'avg_price', 'std': 'std_price'}, inplace=True)
historical_stats['std_price'].fillna(0, inplace=True) # Handle items with single price point

# 2. Define the feature engineering function
def create_features(invoice_df, stats_df):
    # Merge with historical stats to get avg/std prices
    df_merged = pd.merge(invoice_df, stats_df, on=['supplier', 'item'], how='left')
    df_merged['avg_price'].fillna(df_merged['unit_price'], inplace=True) # Fill new items with their own price
    df_merged['std_price'].fillna(0, inplace=True)
    
    # Create features
    df_merged['price_deviation'] = (df_merged['unit_price'] - df_merged['avg_price']) / (df_merged['avg_price'] + 1e-6)
    df_merged['total_mismatch'] = (df_merged['quantity'] * df_merged['unit_price'] - df_merged['total']).abs()
    
    # Select only the features for the model
    features = df_merged[['quantity', 'unit_price', 'total', 'price_deviation', 'total_mismatch']]
    return features

# Apply feature engineering to our training data
features_df = create_features(df, historical_stats)

# --- Model Training ---
# The 'contamination' parameter is an estimate of the proportion of anomalies in the data.
# We set it to our known anomaly rate (25 / 525).
model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(features_df)

# --- Save Model and Historical Stats ---
joblib.dump(model, 'models/anomaly_model.joblib')
joblib.dump(historical_stats, 'models/historical_stats.joblib')

print("✅ Model trained and saved to models/anomaly_model.joblib")
print("✅ Historical stats saved to models/historical_stats.joblib")