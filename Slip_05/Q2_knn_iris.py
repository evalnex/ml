# Q2_knn_iris.py - Machine Learning Practical Solution
from sklearn.datasets import load_iris
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# Initialize K-Nearest Neighbors (KNN) classifier
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print("Accuracy:", knn.score(X_test, y_test))
# Make predictions using the trained model
print("Prediction:", iris.target_names[knn.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
