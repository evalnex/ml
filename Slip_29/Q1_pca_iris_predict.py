from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

iris = load_iris()
pca = PCA(n_components=2)
X_2d = pca.fit_transform(iris.data)

model = LogisticRegression().fit(X_2d, iris.target)
new_flower = pca.transform([[5.1, 3.5, 1.4, 0.2]])
print("Predicted Flower:", iris.target_names[model.predict(new_flower)[0]])
