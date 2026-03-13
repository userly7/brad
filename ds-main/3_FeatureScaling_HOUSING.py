

import numpy as np
import pandas as pd
from sklearn.datasets import load_boston
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Load dataset
boston = load_boston()
df = pd.DataFrame(boston.data, columns=boston.feature_names)

print("\nBoston Housing Dataset (first 5 rows):\n")
print(df.head())

# Standardization (Z-score scaling)
scaler_standard = StandardScaler()
boston_standard = scaler_standard.fit_transform(df)

print("\nBoston Housing after Standardization:\n")
print(pd.DataFrame(boston_standard, columns=df.columns).head())

# Normalization (Min-Max scaling)
scaler_minmax = MinMaxScaler()
boston_minmax = scaler_minmax.fit_transform(df)

print("\nBoston Housing after Min-Max Normalization:\n")
print(pd.DataFrame(boston_minmax, columns=df.columns).head())