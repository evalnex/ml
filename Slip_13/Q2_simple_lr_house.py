import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("house_price.csv")
print("Null values:\n", df.isnull().sum())
df = df.dropna()

X = df.iloc[:, [0]]  # e.g., Area
y = df.iloc[:, -1]   # Price

model = LinearRegression().fit(X, y)
print("Coefficient:", model.coef_[0], "Intercept:", model.intercept_)
print("Predicted Price for 1500 sq.ft:", model.predict([[1500]])[0])
