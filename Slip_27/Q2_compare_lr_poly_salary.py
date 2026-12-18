# Q2_compare_lr_poly_salary.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Load the dataset from CSV file
df = pd.read_csv("Salary_positions.csv").dropna()
X = df.iloc[:, [1]]  # Level
y = df.iloc[:, -1]   # Salary

# Initialize Linear Regression model
lin = LinearRegression().fit(X, y)
# Generate polynomial features
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
# Initialize Linear Regression model
pol_reg = LinearRegression().fit(X_poly, y)

print("Linear R2    :", lin.score(X, y))
print("Polynomial R2:", pol_reg.score(X_poly, y))
# Make predictions using the trained model
print("Poly Predict Level 11:", pol_reg.predict(poly.transform([[11]]))[0])
# Make predictions using the trained model
print("Poly Predict Level 12:", pol_reg.predict(poly.transform([[12]]))[0])
