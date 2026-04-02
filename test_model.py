import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

# Sample input (same order as training)

sample = pd.DataFrame([{
    "no_of_dependents": 2,
    "education": 1,
    "self_employed": 0,
    "income_annum": 500000,
    "loan_amount": 200000,
    "loan_term": 10,
    "cibil_score": 750,
    "residential_assets_value": 1000000,
    "commercial_assets_value": 500000,
    "luxury_assets_value": 200000,
    "bank_asset_value": 300000,
    "loan_income_ratio": 0.4,
    "total_assets": 2000000
}])

# Predict
prediction = model.predict(sample)

print("Prediction:", prediction)