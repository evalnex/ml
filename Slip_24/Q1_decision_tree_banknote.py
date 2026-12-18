# Q1_decision_tree_banknote.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load the dataset from CSV file
df = pd.read_csv("banknote.csv").dropna()
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize Decision Tree classifier
dt = DecisionTreeClassifier().fit(X_train, y_train)
print("Banknote Decision Tree Accuracy:", dt.score(X_test, y_test))
