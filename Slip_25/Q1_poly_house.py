import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

df = pd.read_csv("house_price.csv").dropna()
X = df.iloc[:, [0]]
y = df.iloc[:, -1]

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
model = LinearRegression().fit(X_poly, y)
print("R2 Score:", model.score(X_poly, y))
