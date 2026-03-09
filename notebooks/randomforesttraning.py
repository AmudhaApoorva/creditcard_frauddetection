# ---------------------------------------
# CREDIT CARD FRAUD DETECTION - DAY 6
# Random Forest Model
# ---------------------------------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report


# Dataset Path
DATA_PATH = "C:/Users/AMUDHA APOORVA/OneDrive/Desktop/MY PROJECTS/creditcard/data/creditcard.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Features & Target
X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Amount
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("SMOTE Applied ✅")

# -----------------------
# Random Forest Model
# -----------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_res, y_train_res)

# Predict
y_pred_rf = rf_model.predict(X_test)

# Evaluation
print("\nRANDOM FOREST RESULTS")
print("-----------------------")
print("Accuracy :", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall   :", recall_score(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
import pickle
import os

# Create models folder in main project directory
os.makedirs("../models", exist_ok=True)

# Save model
with open("../models/random_forest_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

print("Model saved successfully ✅")