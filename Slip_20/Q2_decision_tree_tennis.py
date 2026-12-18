# Q2_decision_tree_tennis.py - Machine Learning Practical Solution
import pandas as pd
# Encode categorical labels into numeric values
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load the dataset from CSV file
df = pd.read_csv("tennis.csv").dropna()
for col in df.columns:
    # Encode categorical labels into numeric values
    df[col] = LabelEncoder().fit_transform(df[col])

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Initialize Decision Tree classifier
dt = DecisionTreeClassifier(criterion="entropy").fit(X, y)
print("Accuracy:", dt.score(X, y))
# Make predictions using the trained model
print("Prediction:", dt.predict([X.iloc[0]])[0])
