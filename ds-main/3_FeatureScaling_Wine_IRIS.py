import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("iris.csv")
print("\nWine CSV :-\n")
print(df)

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
print("\nWine CSV after MinMax scaling :-\n")
print(scaler.fit_transform(df))

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
print("\nWine CSV after Standard scaling :-\n")
print(scaler.fit_transform(df))


## Dumnification

iris = pd.read_csv("iris.csv")
print("\niris.head() :-\n")
print(iris.head())

from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
iris['code'] = encoder.fit_transform(iris.species)
print("\n\nPerforming dumnification...")
print("\niris.head() :-\n")
print(iris.head())

print("\niris.tail() :-\n")
print(iris.tail())
