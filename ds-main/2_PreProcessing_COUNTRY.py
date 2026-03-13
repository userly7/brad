import pandas as pd
import numpy as np

# Read CSV file
data = pd.read_csv("data.csv")

print("Original Data:\n")
print(data)

# -----------------------------
# Handling Missing Values
# -----------------------------
print("\nMissing Values:\n")
print(data.isnull().sum())

# Fill missing Age and Salary with mean
data["Age"].fillna(data["Age"].mean(), inplace=True)
data["Salary"].fillna(data["Salary"].mean(), inplace=True)

print("\nData after handling missing values:\n")
print(data)

# -----------------------------
# Detect Outliers (IQR Method)
# -----------------------------
Q1 = data["Salary"].quantile(0.25)
Q3 = data["Salary"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Remove outliers
data_clean = data[(data["Salary"] >= lower) & (data["Salary"] <= upper)]

print("\nData after removing outliers:\n")
print(data_clean)