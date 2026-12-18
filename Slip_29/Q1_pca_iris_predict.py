# Q1_pca_iris_predict.py - Machine Learning Practical Solution
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

iris = load_iris()
# Initialize Principal Component Analysis (PCA)
pca = PCA(n_components=2)
X_2d = pca.fit_transform(iris.data)

# Initialize Logistic Regression classifier
model = LogisticRegression().fit(X_2d, iris.target)
new_flower = pca.transform([[5.1, 3.5, 1.4, 0.2]])
# Make predictions using the trained model
print("Predicted Flower:", iris.target_names[model.predict(new_flower)[0]])
