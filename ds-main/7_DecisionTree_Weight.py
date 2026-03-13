import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("height_weight.csv")

X = df[["Height"]]   # independent variable
y = df["Weight"]     # dependent variable

# Model
model = LinearRegression()
model.fit(X, y)

# Results
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])

# Predict weight for height = 170
pred = model.predict([[170]])
print("Predicted weight for height 170:", pred[0])