import streamlit as st
import pandas as pd
from datetime import date
import cloudpickle

# --------------------------
# Load the model using cloudpickle
# --------------------------
with open("loan_risk_default.pkl", "rb") as f:
    pipeline_loaded = cloudpickle.load(f)

# --------------------------
# Streamlit App
# --------------------------
st.title("Bank Loan Approval System")
st.write("Fill in Customer details:")

# --------------------------
# User Inputs
# --------------------------
loannumber = st.number_input("Number of times you've taken a loan", min_value=0, max_value=100, value=0, step=1)
loanamount = st.number_input("Loan Amount Requested", min_value=1000.0, max_value=1000000.0, value=30000.0, step=1000.0)
totaldue = st.number_input("Total Loan Due", min_value=0.0, max_value=2000000.0, value=34500.0, step=500.0)
termdays = st.number_input("Loan Term (Days)", min_value=1, max_value=365, value=30, step=1)
birthdate = st.date_input("Birthdate", value=date(1982, 8, 31), min_value=date(1900,1,1), max_value=date.today())
employment_status_clients = st.selectbox(
    "Employment Status",
    ["Permanent", "Retired", "Self-Employed", "Student", "Unemployed"]
)

# --------------------------
# Feature Engineering
# --------------------------
age = (date.today() - birthdate).days // 365

# Age group
age_group = pd.cut([age], bins=[18,30,50,100], labels=["Young (18-30)","Middle Aged (31-50)","Older (51+)"])[0]

# Financial features
debt_ratio = loanamount / totaldue if totaldue != 0 else 0
monthly_payment = totaldue / (termdays / 30)
interest_amount = totaldue - loanamount
interest_rate = (interest_amount / loanamount) * 100 if loanamount != 0 else 0
estimated_income = monthly_payment / 0.3
debt_to_income = (monthly_payment / estimated_income) * 100 if estimated_income != 0 else 0

# --------------------------
# Create DataFrame and predict
# --------------------------
if st.button("Should Loan be Taken?"):
    data = {
        "loannumber": loannumber,
        "loanamount": loanamount,
        "totaldue": totaldue,
        "termdays": termdays,
        "age": age,
        "age_group": age_group,  # pass raw string
        "employment_status_clients": employment_status_clients,  # pass raw string
        "debt_ratio": debt_ratio,
        "monthly_payment": monthly_payment,
        "interest_amount": interest_amount,
        "interest_rate": interest_rate,
        "estimated_income": estimated_income,
        "debt_to_income": debt_to_income
    }

    input_df = pd.DataFrame([data])

    # Predict
    prediction = pipeline_loaded.predict(input_df)[0]
    prob = pipeline_loaded.predict_proba(input_df)[0][1]

    # Display results
    st.success(f"Loan Approval Prediction: {'Approved' if prediction==1 else 'Rejected'}")
    st.info(f"Approval Probability: {prob*100:.2f}%")