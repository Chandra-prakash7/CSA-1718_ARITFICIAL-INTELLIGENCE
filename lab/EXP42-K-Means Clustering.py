import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
from sklearn.cluster import KMeans

# Sample dataset with two distinct groups
X = np.array([
    [1, 2], [1, 4], [2, 2], [2, 3],
    [8, 7], [8, 8], [9, 7], [9, 8]
])

# Fit K-Means with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

print("Cluster Labels:", kmeans.labels_)
print("Cluster Centers:\n", kmeans.cluster_centers_)
print("Prediction for [0, 0]:", kmeans.predict([[0, 0]])[0])
print("Prediction for [10, 10]:", kmeans.predict([[10, 10]])[0])
