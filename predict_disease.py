# predict_disease.py

import pandas as pd
import joblib

# Load model and dataset for feature names
model = joblib.load("disease_model.pkl")
data = pd.read_csv("disease_data.csv")
symptoms = data.columns[:-1]  # all columns except 'disease'

print("\nAvailable Symptoms:")
print(", ".join(symptoms))

# User input
user_input = {}
for symptom in symptoms:
    val = input(f"Do you have {symptom}? (1 for Yes, 0 for No): ")
    user_input[symptom] = int(val)

# Convert to DataFrame
user_df = pd.DataFrame([user_input])

# Predict
prediction = model.predict(user_df)[0]
print("\n🩺 Based on your symptoms, you may have:", prediction)
