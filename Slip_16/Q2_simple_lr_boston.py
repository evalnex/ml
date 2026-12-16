import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("boston_houses.csv").dropna()
X = df[["RM"]]
y = df["Price"]

model = LinearRegression().fit(X, y)
print("R2 Score:", model.score(X, y))
print("Predicted Price for 6 rooms:", model.predict([[6]])[0])
