import streamlit as st
import pandas as pd
import pickle
import numpy as np
#Load model
with open("churn_model.pk1", "rb") as f:
    model = pickle.load(f)
st.set_page_config(page_title="Churn Analytics Pro", layout="wide")
st.title("Customer Churn Intelligence Dashboard")
st.markdown("Predict the likelihood of customer cancellation using Machine learning")
#SIDEBAR: singlr prediction
st.sidebar.header("Individual Customer Analysis")
tenure = st.sidebar.slider("Tenure (Months)", 8, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Charges($)", 8, 200, 70)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One Year", "Two Years"])
#Simple mapping for individual prediction
#(In a prediction you have used a sav ed labelencoder/One hot encode)
contract_code = 0 if contract == "Month-to-Month" else(1 if contract == "One year" else 2)
input_data = np.array([[tenure, monthly_charges,contract_code] + [0]* 16]) 
prediction = model.predict(input_data)
prob = model.predict_proba(input_data)[0][1]
if prediction[0] == 1:
        st.sidebar.error(f"High Risks1: {prob:.2%} chance of churn")
else:
        st.sidebar.success(f"Low Risk {prob:.2%} chance of churn")
#Main page
st.subheader("Bulk Prediction")
uploaded_file = st.file_uploader("upload customer csv file for batch processing", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    #ensure data preprocessing matches traininh here
    #prediction =  model.predict(precessed data)
    st.write("Results Preview")
    st.dataframe(data.head())
    st.download_button("Down load processed Results", "results.csv", "text/csv")