
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load Iris dataset
df = pd.read_csv("iris.csv")   # make sure iris.csv has columns: sepal.length, sepal.width, petal.length, petal.width, species

# Select predictor (X) and target (y)
X = df[["petal.length"]]
y = df["petal.width"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Results
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R-squared:", r2_score(y_test, y_pred))

# Visualization
plt.scatter(X_test, y_test, color="blue", label="Actual")
plt.plot(X_test, y_pred, color="red", linewidth=2, label="Predicted")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Linear Regression: Petal Width vs Petal Length")
plt.legend()
plt.show()