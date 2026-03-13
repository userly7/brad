import pandas as pd

# Read CSV file
data = pd.read_csv("cars.csv")

print("Original Data:\n")
print(data)

# 1. Display cars having Sell Price > 4000
print("\nCars with Sell Price > 4000:\n")
filtered = data[data["Sell Price"] > 4000]
print(filtered)

# 2. Sort data in ascending order by Sell Price
print("\nSorted Data (Ascending Order by Sell Price):\n")
sorted_data = data.sort_values(by="Sell Price")
print(sorted_data)

# 3. Group data according to Make
print("\nGrouped Data by Make:\n")
grouped = data.groupby("Make")
print(grouped.first())