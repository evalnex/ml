# Q1_pca_iris.py - Machine Learning Practical Solution
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

iris = load_iris()
# Initialize Principal Component Analysis (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(iris.data)

print("Original Shape:", iris.data.shape)
print("Reduced Shape :", X_pca.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
