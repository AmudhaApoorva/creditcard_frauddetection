#day3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("C:/Users/AMUDHA APOORVA/OneDrive/Desktop/MY PROJECTS/creditcard/data/creditcard.csv")

# -----------------------------
# STEP 1: Amount Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.histplot(data['Amount'], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Count")
plt.show()

# -----------------------------
# STEP 2: Feature Scaling
# -----------------------------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
data['Amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1,1))

print("\nScaled Amount Sample:")
print(data['Amount'].head())

# -----------------------------
# STEP 3: Separate Features & Target
# -----------------------------
X = data.drop('Class', axis=1)
y = data['Class']

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# -----------------------------
# STEP 4: Train-Test Split
# -----------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)