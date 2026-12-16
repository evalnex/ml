from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

for k in ["linear", "poly", "rbf", "sigmoid"]:
    svm = SVC(kernel=k).fit(X_train, y_train)
    print(f"Kernel={k:7s} | Accuracy={svm.score(X_test, y_test):.3f}")

best_svm = SVC(kernel="rbf").fit(X_train, y_train)
print("Predicted Flower:", iris.target_names[best_svm.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
