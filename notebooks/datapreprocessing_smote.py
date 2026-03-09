# ---------------------------------------
# CREDIT CARD FRAUD DETECTION - DAY 4
# ---------------------------------------

# STEP 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# STEP 2: Load Dataset
df = pd.read_csv("C:/Users/AMUDHA APOORVA/OneDrive/Desktop/MY PROJECTS/creditcard/data/creditcard.csv")

print("Dataset Loaded Successfully ✅")
print(df.head())


# STEP 3: Feature & Target Split
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nOriginal Class Distribution:")
print(y.value_counts())


# STEP 4: Scaling (Amount column)
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])


# STEP 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Data Shape:", X_train.shape)
print("Test Data Shape:", X_test.shape)


# STEP 6: Apply SMOTE (ONLY on Training Data)
smote = SMOTE(random_state=42)

X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_res.value_counts())


# STEP 7: Visualize Balanced Data
plt.figure(figsize=(6,4))
sns.countplot(x=y_train_res)
plt.title("Balanced Class Distribution After SMOTE")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Count")
plt.show()


print("\nDAY 4 COMPLETED SUCCESSFULLY 🎉")