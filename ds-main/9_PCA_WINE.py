import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Wine Quality dataset
df = pd.read_csv("winequality-red.csv")   # or winequality-white.csv
print("\nOriginal dataset:\n")
print(df.head())

# Features (drop target column 'quality')
X = df.drop("quality", axis=1).values
y = df["quality"].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Explained variance ratio
evr = pca.explained_variance_ratio_
print("\nExplained Variance Ratio:\n", evr)

# Cumulative variance
cvr = np.cumsum(evr)
print("\nCumulative Explained Variance:\n", cvr)

# Plot cumulative variance
plt.figure(figsize=(8,6))
plt.plot(cvr, marker="o", linestyle="--")
plt.title("Explained Variance Ratio (Wine Quality)")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.grid(True)
plt.show()

# Select number of components (95% variance)
n_components = np.argmax(cvr >= 0.95) + 1
print("Number of principal components to explain 95% variance:", n_components)

# Reduce dimensionality
pca = PCA(n_components=n_components)
wine_pca = pca.fit_transform(X_scaled)

# Visualize first two components
plt.figure(figsize=(8,6))
plt.scatter(wine_pca[:, 0], wine_pca[:, 1], c=y, cmap="viridis", s=50, alpha=0.5)
plt.title("Wine Quality Data in Reduced Dimension Space")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Wine Quality Score")
plt.show()