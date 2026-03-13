import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


iris = load_iris()
x, y = iris.data, iris.target

scaler = StandardScaler()
x = scaler.fit_transform(x)

pca = PCA()
pca.fit_transform(x)
evr = pca.explained_variance_ratio_
print("\nData in 'evr' :-", evr, sep='\n', end='\n\n')


cvr = np.cumsum(evr)
print("\nData in 'cvr' :-", cvr, sep='\n', end='\n\n')


plt.figure(figsize=(8,6))
plt.plot(cvr, marker="o", linestyle="--")
plt.title("Explained Variance Ratio")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.grid(True)
plt.show()


n_components = np.argmax(cvr >= 0.95) + 1
print("Number of principal components to explain 95% of variance:", n_components)


pca = PCA(n_components=n_components)
pca_data = pca.fit_transform(x)

plt.figure(figsize=(8,6))
plt.scatter(pca_data[:, 0], pca_data[:, 1], c=y, cmap="viridis", s=50, alpha=0.5)
plt.title("Data in Reduced-dimenstion Space")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Target")
plt.show()
