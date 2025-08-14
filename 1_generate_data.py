import pandas as pd
import numpy as np
import os

# Create data directory if it doesn't exist
if not os.path.exists('data'):
    os.makedirs('data')

# --- Configuration ---
suppliers = ['Office Supplies Co.', 'Tech Innovators Inc.', 'Global Paper Corp']
items = {
    'Office Supplies Co.': {'A4 Paper Ream': 250, 'Stapler': 500, 'Ink Cartridge': 3000},
    'Tech Innovators Inc.': {'USB-C Cable': 800, 'Wireless Mouse': 1500, 'Laptop Stand': 2000},
    'Global Paper Corp': {'A4 Paper Ream': 245, 'Envelopes (Box of 100)': 400}
}
N_NORMAL_INVOICES = 500
N_ANOMALOUS_INVOICES = 25

# --- Invoice Generation ---
invoice_data = []

# Generate Normal Invoices
for _ in range(N_NORMAL_INVOICES):
    supplier = np.random.choice(suppliers)
    item = np.random.choice(list(items[supplier].keys()))
    base_price = items[supplier][item]
    
    quantity = np.random.randint(1, 15)
    unit_price = base_price + np.random.normal(0, base_price * 0.02) # Slight normal price variation
    total = quantity * unit_price
    
    invoice_data.append([supplier, item, quantity, round(unit_price, 2), round(total, 2), 'normal'])

# Generate Anomalous Invoices
for _ in range(N_ANOMALOUS_INVOICES):
    supplier = np.random.choice(suppliers)
    item = np.random.choice(list(items[supplier].keys()))
    base_price = items[supplier][item]
    
    # Introduce anomalies
    anomaly_type = np.random.choice(['price_hike', 'wrong_total', 'high_quantity'])
    
    if anomaly_type == 'price_hike':
        quantity = np.random.randint(1, 15)
        unit_price = base_price * np.random.uniform(1.5, 2.5) # Significant price hike
        total = quantity * unit_price
    elif anomaly_type == 'wrong_total':
        quantity = np.random.randint(1, 15)
        unit_price = base_price + np.random.normal(0, base_price * 0.02)
        total = quantity * unit_price * np.random.uniform(0.5, 0.8) # Incorrect total calculation
    else: # high_quantity
        quantity = np.random.randint(50, 100) # Unusually high quantity
        unit_price = base_price + np.random.normal(0, base_price * 0.02)
        total = quantity * unit_price

    invoice_data.append([supplier, item, quantity, round(unit_price, 2), round(total, 2), 'anomaly'])

# --- Create and Save DataFrame ---
df = pd.DataFrame(invoice_data, columns=['supplier', 'item', 'quantity', 'unit_price', 'total', 'label'])
df.to_csv('data/historical_invoices.csv', index=False)

print("✅ Synthetic data generated and saved to data/historical_invoices.csv")