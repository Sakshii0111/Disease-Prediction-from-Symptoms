# disease_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("disease_data.csv")

# Features (symptoms) and target (disease)
X = data.drop("disease", axis=1)
y = data["disease"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model trained successfully. Accuracy: {acc*100:.2f}%")

# Save model
joblib.dump(model, "disease_model.pkl")
print("Model saved as disease_model.pkl")
