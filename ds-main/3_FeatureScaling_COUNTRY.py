import pandas as pd

# Load dataset
df = pd.read_csv("country_data.csv")
print("\nOriginal dataset :-\n")
print(df.head())

# Perform dummification (one-hot encoding)
df_dummies = pd.get_dummies(df, columns=["Country"], drop_first=False)

# Encode Purchased (Yes/No → 1/0)
df_dummies["Purchased"] = df_dummies["Purchased"].map({"Yes": 1, "No": 0})

print("\n\nPerforming dummification...\n")
print("\nAfter dummification (head) :-\n")
print(df_dummies.head())

print("\nAfter dummification (tail) :-\n")
print(df_dummies.tail())