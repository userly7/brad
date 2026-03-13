import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report


# Load iris dataset to create a binary classification problem
iris = load_iris()
df = pd.DataFrame(np.c_[iris.data, iris.target], columns=iris.feature_names+["species"])
print("\nData in 'df' :-", df, sep='\n', end='\n\n')


binary_df = df[df["species"] != 2]
print("\nData in 'binary_df' :-", binary_df, sep='\n', end='\n\n')


x = binary_df.drop("species", axis=1)
y = binary_df["species"]


x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

def evaluate(model):
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    print("\nAccuracy:", accuracy_score(y_test, y_pred),
          "\nPrecision:", precision_score(y_test, y_pred),
          "\nRecall:", recall_score(y_test, y_pred))
    print("\nClassification Report :-\n",
          classification_report(y_test, y_pred))


print("\n\n# Logistic Regression Metrics:-")
model = LogisticRegression()
evaluate(model)


print("\n\n# Decision Tree Metrics :-")
model = DecisionTreeClassifier()
evaluate(model)
