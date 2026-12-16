from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

iris = load_iris()
pca = PCA(n_components=2)
X_pca = pca.fit_transform(iris.data)

print("Original Shape:", iris.data.shape)
print("Reduced Shape :", X_pca.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
