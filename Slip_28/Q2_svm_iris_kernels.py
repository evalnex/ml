# Q2_svm_iris_kernels.py - Machine Learning Practical Solution
from sklearn.datasets import load_iris
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

iris = load_iris()
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

for k in ["linear", "poly", "rbf", "sigmoid"]:
    # Initialize Support Vector Machine (SVM) classifier
    svm = SVC(kernel=k).fit(X_train, y_train)
    print(f"Kernel={k:7s} | Accuracy={svm.score(X_test, y_test):.3f}")

# Initialize Support Vector Machine (SVM) classifier
best_svm = SVC(kernel="rbf").fit(X_train, y_train)
# Make predictions using the trained model
print("Predicted Flower:", iris.target_names[best_svm.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
