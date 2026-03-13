import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("playtennis.csv")

print("Dataset:\n", df)

# Encode categorical data
le_outlook = LabelEncoder()
le_wind = LabelEncoder()
le_play = LabelEncoder()

df["Outlook"] = le_outlook.fit_transform(df["Outlook"])
df["Wind"] = le_wind.fit_transform(df["Wind"])
df["PlayTennis"] = le_play.fit_transform(df["PlayTennis"])

# Features and target
X = df[["Outlook","Wind"]]
y = df["PlayTennis"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Decision Tree model
model = DecisionTreeClassifier()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("\nPredictions:", y_pred)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))