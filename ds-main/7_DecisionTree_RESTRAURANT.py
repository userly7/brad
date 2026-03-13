import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# Load dataset
df = pd.read_csv("restaurant_wait.csv")
print("\nOriginal dataset:\n")
print(df.head())

# Encode categorical variables
df_encoded = pd.get_dummies(df.drop("Wait", axis=1))
y = df["Wait"].map({"Yes": 1, "No": 0})

# Build Decision Tree
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(df_encoded, y)

# Interpret rules
rules = export_text(tree, feature_names=list(df_encoded.columns))
print("\nDecision Tree Rules:\n")
print(rules)