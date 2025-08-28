import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

st.set_option('deprecation.showPyplotGlobalUse', False)

st.title("💓 Cardiovascular Risk Predictor with Explainability")

st.markdown("Predict 10-year risk of heart disease using Framingham EHR data and interpret it using SHAP.")

age = st.slider("Age", 30, 80, 50)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cigsPerDay = st.slider("Cigarettes per Day", 0, 70, 0)
totChol = st.slider("Total Cholesterol", 100, 500, 200)
sysBP = st.slider("Systolic BP", 90, 200, 120)
glucose = st.slider("Glucose", 50, 300, 80)
BMI = st.slider("BMI", 15.0, 50.0, 25.0)

input_data = np.array([[age, sex, cigsPerDay, totChol, sysBP, glucose, BMI]])
feature_names = ["age", "sex", "cigsPerDay", "totChol", "sysBP", "glucose", "BMI"]
input_df = pd.DataFrame(input_data, columns=feature_names)

model = joblib.load("app/model.pkl")
prediction = model.predict_proba(input_data)[0][1]

if st.button("Predict"):
    st.metric("10-Year CHD Risk", f"{prediction:.2%}")

    # SHAP Explainability
    st.subheader("Feature Contribution (SHAP Values)")
    explainer = shap.Explainer(model)
    shap_values = explainer(input_df)

    fig = shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(bbox_inches='tight')
    st.info("Positive SHAP values push prediction towards higher risk.")
