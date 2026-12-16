import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv("salary_positions.csv").dropna()
X = df.iloc[:, [1]]
y = df.iloc[:, -1]

poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
model = LinearRegression().fit(X_poly, y)
print("R2 Score:", model.score(X_poly, y))
