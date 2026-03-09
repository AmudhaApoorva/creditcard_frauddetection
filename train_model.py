import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("realistic_fraud_data.csv")

# Convert Device Type to numbers
df["Device_Type"] = df["Device_Type"].map({
    "Mobile": 0,
    "Laptop": 1,
    "ATM": 2
})

X = df.drop("Fraud", axis=1)
y = df["Fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

joblib.dump(model, "models/realistic_fraud_model.pkl")

print("Model Trained & Saved Successfully!")