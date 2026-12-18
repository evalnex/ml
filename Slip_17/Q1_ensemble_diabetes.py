# Q1_ensemble_diabetes.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Load the dataset from CSV file
df = pd.read_csv("diabetes.csv").dropna()
X, y = df.iloc[:, :-1], df.iloc[:, -1]
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize Random Forest classifier
rf = RandomForestClassifier(random_state=42).fit(X_train, y_train)
# Train the model on training data
gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
# Initialize Logistic Regression classifier
voting = VotingClassifier([("lr", LogisticRegression(max_iter=500)), ("dt", DecisionTreeClassifier())]).fit(X_train, y_train)
# Initialize Logistic Regression classifier
stacking = StackingClassifier([("rf", RandomForestClassifier()), ("dt", DecisionTreeClassifier())], final_estimator=LogisticRegression()).fit(X_train, y_train)

print("Bagging (RF):", rf.score(X_test, y_test))
print("Boosting (GB):", gb.score(X_test, y_test))
print("Voting       :", voting.score(X_test, y_test))
print("Stacking     :", stacking.score(X_test, y_test))
