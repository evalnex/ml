# Q2_poly_salary.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Load the dataset from CSV file
df = pd.read_csv("salary_positions.csv").dropna()
X = df.iloc[:, [1]]
y = df.iloc[:, -1]

# Generate polynomial features
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
# Initialize Linear Regression model
model = LinearRegression().fit(X_poly, y)
print("R2 Score:", model.score(X_poly, y))
