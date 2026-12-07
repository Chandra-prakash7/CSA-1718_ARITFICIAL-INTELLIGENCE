from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

data = load_iris()
X = data.data

pca = PCA(n_components=2)
result = pca.fit_transform(X)

print("Original Shape:", X.shape)
print("Reduced Shape:", result.shape)
print(result[:5])