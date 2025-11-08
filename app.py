# app.py

import streamlit as st
import pandas as pd
import joblib

# Load model and data
model = joblib.load("disease_model.pkl")
data = pd.read_csv("disease_data.csv")
symptoms = data.columns[:-1]

st.title("🩺 Disease Prediction from Symptoms")
st.write("Select your symptoms below:")

user_input = {}
for s in symptoms:
    user_input[s] = st.checkbox(s.capitalize())

if st.button("Predict Disease"):
    user_df = pd.DataFrame([user_input])
    prediction = model.predict(user_df)[0]
    st.success(f"Based on symptoms, you may have: **{prediction}**")
