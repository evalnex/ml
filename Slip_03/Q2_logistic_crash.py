# Q2_logistic_crash.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load the dataset from CSV file
df = pd.read_csv("crash.csv").dropna()
X = df[["age", "speed"]]  # adjust column names if needed
y = df["survived"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize Logistic Regression classifier
model = LogisticRegression().fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
# Make predictions using the trained model
print("Predict (age=30, speed=50):", model.predict([[30, 50]])[0])
