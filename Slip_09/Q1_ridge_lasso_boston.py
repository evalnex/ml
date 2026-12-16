import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso

df = pd.read_csv("boston_houses.csv").dropna()
X = df[["RM"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

ridge = Ridge(alpha=1.0).fit(X_train, y_train)
lasso = Lasso(alpha=0.1).fit(X_train, y_train)

print("Ridge R2:", ridge.score(X_test, y_test), "| 5 Rooms Price:", ridge.predict([[5]])[0])
print("Lasso R2:", lasso.score(X_test, y_test), "| 5 Rooms Price:", lasso.predict([[5]])[0])
