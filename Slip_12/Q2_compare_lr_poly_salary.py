import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv("Salary_positions.csv").dropna()
X = df.iloc[:, [1]]  # Level
y = df.iloc[:, -1]   # Salary

lin = LinearRegression().fit(X, y)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
pol_reg = LinearRegression().fit(X_poly, y)

print("Linear R2    :", lin.score(X, y))
print("Polynomial R2:", pol_reg.score(X_poly, y))
print("Poly Predict Level 11:", pol_reg.predict(poly.transform([[11]]))[0])
print("Poly Predict Level 12:", pol_reg.predict(poly.transform([[12]]))[0])
