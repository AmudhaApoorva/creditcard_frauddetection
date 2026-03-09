#day1 &2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
data = pd.read_csv("C:/Users/AMUDHA APOORVA/OneDrive/Desktop/MY PROJECTS/creditcard/data/creditcard.csv")

# -----------------------------
# STEP 1: Basic Information
# -----------------------------
print("First 5 rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nMissing Values:")
print(data.isnull().sum())

# -----------------------------
# STEP 2: Class Distribution
# -----------------------------
print("\nClass Distribution:")
print(data['Class'].value_counts())

print("\nUnique Class Values:")
print(data['Class'].unique())

# -----------------------------
# STEP 3: Visualization
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=data)
plt.title("Fraud vs Normal Transactions")
plt.yscale('log')   # Log scale so fraud bar also visible
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Count (Log Scale)")
plt.show()