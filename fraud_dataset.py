import pandas as pd
import random

data = []

for i in range(1000):
    amount = random.randint(100, 100000)
    location_risk = random.randint(0, 10)
    device = random.choice(["Mobile", "Laptop", "ATM"])
    international = random.choice([0, 1])
    attempts = random.choice([0, 1])
    night = random.choice([0, 1])

    fraud = 0

    # Fraud Logic
    if amount > 50000 and international == 1:
        fraud = 1
    elif attempts == 1 and amount > 30000:
        fraud = 1
    elif night == 1 and location_risk > 7:
        fraud = 1

    data.append([amount, location_risk, device, international, attempts, night, fraud])

df = pd.DataFrame(data, columns=[
    "Amount",
    "Location_Risk",
    "Device_Type",
    "International",
    "Multiple_Attempts",
    "Night_Transaction",
    "Fraud"
])

df.to_csv("realistic_fraud_data.csv", index=False)

print("Dataset Created Successfully!")