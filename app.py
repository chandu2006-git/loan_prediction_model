import streamlit as st
import pandas as pd
import joblib

# ================================
# LOAD MODEL
# ================================
model = joblib.load("model.pkl")

st.set_page_config(page_title="Loan Prediction", page_icon="🏦")
st.title("🏦 Loan Prediction System")

st.write("Enter applicant details 👇")

# ================================
# INPUTS
# ================================
col1, col2 = st.columns(2)

with col1:
    dependents = st.number_input("No. of Dependents", min_value=0, step=1)
    income = st.number_input("Annual Income", min_value=0)
    loan_amount = st.number_input("Loan Amount", min_value=0)
    loan_term = st.number_input("Loan Term (years)", min_value=0, step=1)
    cibil = st.number_input("CIBIL Score", min_value=0, max_value=900, step=1)

with col2:
    res_assets = st.number_input("Residential Assets", min_value=0)
    com_assets = st.number_input("Commercial Assets", min_value=0)
    lux_assets = st.number_input("Luxury Assets", min_value=0)
    bank_assets = st.number_input("Bank Assets", min_value=0)

    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_emp = st.selectbox("Self Employed", ["Yes", "No"])

# ================================
# ENCODE INPUTS
# ================================
education = 1 if education == "Graduate" else 0
self_emp = 1 if self_emp == "Yes" else 0

# ================================
# FEATURE ENGINEERING
# ================================
loan_income_ratio = loan_amount / income if income != 0 else 0
total_assets = res_assets + com_assets + lux_assets + bank_assets

# ================================
# PREDICTION
# ================================
if st.button("Predict Loan Status 🚀"):

    input_df = pd.DataFrame([{
        "no_of_dependents": dependents,
        "education": education,
        "self_employed": self_emp,
        "income_annum": income,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil,
        "residential_assets_value": res_assets,
        "commercial_assets_value": com_assets,
        "luxury_assets_value": lux_assets,
        "bank_asset_value": bank_assets,
        "loan_income_ratio": loan_income_ratio,
        "total_assets": total_assets
    }])

    prediction = model.predict(input_df)[0]

    # ================================
    # OUTPUT
    # ================================
    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")