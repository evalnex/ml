import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("diabetes.csv").dropna()
X, y = df.iloc[:, :-1], df.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(random_state=42).fit(X_train, y_train)
gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
voting = VotingClassifier([("lr", LogisticRegression(max_iter=500)), ("dt", DecisionTreeClassifier())]).fit(X_train, y_train)
stacking = StackingClassifier([("rf", RandomForestClassifier()), ("dt", DecisionTreeClassifier())], final_estimator=LogisticRegression()).fit(X_train, y_train)

print("Bagging (RF):", rf.score(X_test, y_test))
print("Boosting (GB):", gb.score(X_test, y_test))
print("Voting       :", voting.score(X_test, y_test))
print("Stacking     :", stacking.score(X_test, y_test))
