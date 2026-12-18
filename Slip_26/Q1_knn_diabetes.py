# Q1_knn_diabetes.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load the dataset from CSV file
df = pd.read_csv("diabetes.csv").dropna()
X, y = df.iloc[:, :-1], df.iloc[:, -1]
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

best_k, best_acc = 1, 0
for k in range(1, 16):
    # Initialize K-Nearest Neighbors (KNN) classifier
    acc = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test)
    if acc > best_acc:
        best_k, best_acc = k, acc

print(f"Optimal K = {best_k} with Accuracy = {best_acc:.3f}")
# Initialize K-Nearest Neighbors (KNN) classifier
model = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
# Make predictions using the trained model
print("New Patient Prediction (1=Diabetic, 0=No):", model.predict([X_test.iloc[0]])[0])
