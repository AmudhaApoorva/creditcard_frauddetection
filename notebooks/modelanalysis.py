# ---------------------------------------
# CREDIT CARD FRAUD DETECTION - DAY 7
# Model Analysis + Save Model
# ---------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, roc_auc_score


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
# Train Random Forest
# -----------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_res, y_train_res)

y_pred = rf_model.predict(X_test)

print("\nMODEL RESULTS")
print("----------------")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# -----------------------
# FEATURE IMPORTANCE
# -----------------------
importances = rf_model.feature_importances_
feature_names = X.columns

indices = np.argsort(importances)[-10:]

plt.figure(figsize=(8,6))
plt.title("Top 10 Important Features")
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel("Importance Score")
plt.show()


# -----------------------
# ROC CURVE
# -----------------------
y_prob = rf_model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label="AUC = %.4f" % auc_score)
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.show()

print("AUC Score:", auc_score)


# -----------------------
# SAVE MODEL
# -----------------------
model_folder = "C:/Users/AMUDHA APOORVA/OneDrive/Desktop/MY PROJECTS/creditcard/models"
os.makedirs(model_folder, exist_ok=True)

model_path = model_folder + "/random_forest_model.pkl"

with open(model_path, "wb") as file:
    pickle.dump(rf_model, file)

print("Model Saved Successfully ✅")