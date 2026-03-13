

from sklearn.cluster import KMeans
from sklearn import metrics
from scipy.spatial.distance import cdist
import numpy as np
import matplotlib.pyplot as plt


# Creating the data
x1 = np.array([3, 1, 1, 2, 1, 6, 6, 6, 5, 6, 7, 8, 9, 8, 9, 9, 8, 4, 4, 5, 4])
x2 = np.array([5, 4, 5, 6, 5, 8, 6, 7, 6, 7, 1, 2, 1, 2, 3, 2, 3, 9, 10, 9, 10])
x = np.array(list(zip(x1, x2)))
print("\nData in 'x' :-", x, sep='\n', end='\n\n')


# Visualizing the data
plt.plot()
plt.xlim([0, 10])
plt.ylim([0, 10])
plt.title("Dataset")
plt.scatter(x1, x2)
plt.show()


distortions = {}
inertias = {}
K = range(1, 10)
for k in K:
    # Building and fitting the model
    model = KMeans(n_clusters=k).fit(x)
    model.fit(x)
    # distortions[k] = sum(np.min(cdist(x, model.cluster_centers_,
    #     "euclidean"), axis=1)**2) / x.shape[0]
    distortions[k] = model.inertia_ / x.shape[0]
    inertias[k] = model.inertia_


print("\nValues of distortions")
for key, val in distortions.items():
   print("%s: %s" %(key, val))


print("\nValues of inertias")
for key, val in inertias.items():
   print("%s: %s" %(key, val))


plt.plot(K, distortions.values(), 'bx-')
plt.xlabel("Values of K")
plt.ylabel("Distortion")
plt.title("The Elbow Method using Distortion")
plt.show()

