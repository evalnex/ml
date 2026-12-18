# Q1_simple_lr_salary.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load the dataset from CSV file
df = pd.read_csv("Salary_positions.csv").dropna()
X = df.iloc[:, [1]]  # Level
y = df.iloc[:, -1]   # Salary

# Initialize Linear Regression model
model = LinearRegression().fit(X, y)
# Make predictions using the trained model
print("Level 11 Salary:", model.predict([[11]])[0])
# Make predictions using the trained model
print("Level 12 Salary:", model.predict([[12]])[0])
