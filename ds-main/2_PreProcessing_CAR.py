import pandas as pd

# Read CSV file
data = pd.read_csv("cars.csv")

print("\nOriginal Data:\n")
print(data)

# 1. Display cars with Buy Price >= 3000
print("\nCars with Buy Price >= 3000:\n")
filtered = data[data["Buy Price"] >= 3000]
print(filtered)

# 2. Sort data in ascending order (by Buy Price)
print("\nSorted Data (Ascending by Buy Price):\n")
sorted_data = data.sort_values(by="Buy Price", ascending=True)
print(sorted_data)

# 3. Group data according to Model
print("\nGrouped by Model:\n")
grouped = data.groupby("Model")
print(grouped.first())