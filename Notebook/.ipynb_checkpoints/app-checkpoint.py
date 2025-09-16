import streamlit as st
import pandas as pd
import pickle
import numpy as np

with open('customer_churn_model.pkl', 'rb') as f:
    model_data = pickle.load(f)
loaded_model = model_data['model']

with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

st.set_page_config(layout="wide")
st.title("Customer Churn Prediction App")
st.write("Enter customer details to predict churn risk.")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Demographics & Service Information")
    gender = st.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    st.subheader("Account & Billing Information")
    tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
    TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=100.0)
    OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
    PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

if st.button("Predict Churn"):
    input_data = {
        'gender': [gender],
        'SeniorCitizen': [SeniorCitizen],
        'Partner': [Partner],
        'Dependents': [Dependents],
        'tenure': [tenure],
        'PhoneService': [PhoneService],
        'MultipleLines': [MultipleLines],
        'InternetService': [InternetService],
        'OnlineSecurity': [OnlineSecurity],
        'OnlineBackup': [OnlineBackup],
        'DeviceProtection': [DeviceProtection],
        'TechSupport': [TechSupport],
        'StreamingTV': [StreamingTV],
        'StreamingMovies': [StreamingMovies],
        'Contract': [Contract],
        'PaperlessBilling': [PaperlessBilling],
        'PaymentMethod': [PaymentMethod],
        'MonthlyCharges': [MonthlyCharges],
        'TotalCharges': [TotalCharges]
    }

    input_df = pd.DataFrame(input_data)
    for column, encoder in encoders.items():
        try:
            input_df[column] = encoder.transform(input_df[column])
        except ValueError as e:
            st.error(f"Error encoding column '{column}': {e}. Please check the input data.")
            st.stop()
    feature_names = model_data['features_names']
    input_df = input_df[feature_names]
    prediction = loaded_model.predict(input_df)
    pred_prob = loaded_model.predict_proba(input_df)
    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.error("The customer is likely to **Churn**.")
        st.image('https://i.imgur.com/gK4e5Ea.png', caption='High Churn Risk', width=100)
    else:
        st.success("The customer is likely **not to Churn**.")
        st.image('https://i.imgur.com/uR4o5Uo.png', caption='Low Churn Risk', width=100)

    st.write(f"Confidence Score: {pred_prob[0][1]:.2f}")