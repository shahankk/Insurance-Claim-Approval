import numpy as np
import joblib
import streamlit as st
from PIL import Image

model=joblib.load("model.pkl")
le=joblib.load("le.pkl")
oe=joblib.load("oe.pkl")

st.set_page_config(page_title="Insurance Claim Approval",layout="wide")
#st.title("Insurance Claim Approval Prediction")
st.markdown("<h1 style='text-align: center;'>Insurance Claim Approval Prediction</h1>", unsafe_allow_html=True)
#st.header("AI Powered Insurance Claim Decision Support")
st.markdown("<h2 style='text-align: center;'>AI Powered Insurance Claim Decision Support</h2>", unsafe_allow_html=True)
#st.image("Insurance.jpg",width=500)
col1, col2, col3 = st.columns([1, 2, 1])  # Center column is wider
with col2:
    st.image("Insurance.jpg", caption="Insurance Overview", width=350)
st.markdown(""" 'This project leverages machine learning to predict the likelihood of insurance claim approval based on customer,
            policy, and claim-related attributes. By analyzing key factors such as fraud risk, documentation, claim vs. coverage amount, and claim history, the system provides a transparent, data-driven decision framework. The solution is designed with a realistic dataset, branded UI, and stakeholder-friendly reporting,
            making it both technically robust and business-ready.'""")
age=st.number_input("Enter your age",min_value=10,max_value=99)
annual_income=st.slider("Enter your annual income",min_value=100,max_value=600000,step=100)
poli_options=['Health', 'Auto', 'Life', 'Property']
policy_type=st.selectbox("Enter your policy type",poli_options)
coverage_amount=st.slider("Expected coverage",min_value=100,max_value=600000,step=100)
claim_amount=st.slider("Claim Amount",min_value=100,max_value=200000,step=100)
past_claim=st.number_input("Past Claim",min_value=0,max_value=15,step=1)
doc_sub=st.number_input("Homany Documment Submitted",min_value=0,max_value=15,step=1)
Fraud_option=["Low","Medium","High"]
Fraud_Risk=st.select_slider("Fraud Risk",Fraud_option)

if st.button("Click"):
    try:
        policy_type=le.transform([policy_type])[0]
        Fraud_Risk=oe.transform([[Fraud_Risk]])[0][0]

        Features=[[age,annual_income,policy_type,coverage_amount,claim_amount,past_claim,doc_sub,Fraud_Risk]]

        prediction=model.predict(Features)
        if prediction[0] == 1:
            st.success("✅ Claim Approved: The submitted claim meets policy requirements.")
        else:
            st.error("❌ Claim Not Approved: Please review documentation and claim details.")
    except Exception as e:
        st.error(f'Error in Prediction: {e}')
            