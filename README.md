# Credit Card Fraud Detection

This project uses Machine Learning to detect fraudulent credit card transactions.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- SMOTE
- Logistic Regression
- Random Forest
- Streamlit

## Dataset
Dataset used from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Project Workflow
Day 1 & 2 – Dataset loading and exploration  
Day 3 – Fraud distribution analysis  
Day 4 – Data preprocessing and SMOTE  
Day 5 – Logistic Regression model training  
Day 6 – Random Forest model training
## 📊 Dataset Source and Data Imbalance Handling

This project uses the **Credit Card Fraud Detection Dataset** available on Kaggle.

🔗 Dataset Link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Why this Dataset?

This dataset contains real-world anonymized credit card transaction data collected by European cardholders. It is widely used for **fraud detection research and machine learning experiments** because it includes both legitimate and fraudulent transactions.

The dataset contains **284,807 transactions**, but only **492 transactions are fraudulent**, which means the dataset is **highly imbalanced**.

### Why Synthetic Data (SMOTE) Was Used

Because fraudulent transactions are extremely rare, machine learning models trained directly on the dataset tend to become **biased toward normal transactions** and may fail to detect fraud correctly.

To solve this problem, **SMOTE (Synthetic Minority Oversampling Technique)** was applied to the training data.

SMOTE generates **synthetic fraud samples** by creating new data points based on the existing fraudulent transactions. This helps to:

* Balance the dataset
* Improve the model's ability to detect fraud
* Reduce bias toward the majority (normal) class
* Improve recall for fraudulent transactions

By using SMOTE, the model learns better patterns of fraudulent behavior and performs more effectively in fraud detection.
#Frontend
used streamlit for frontend



## Author
Amudha Apoorva
