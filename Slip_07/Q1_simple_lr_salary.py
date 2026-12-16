import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Salary_positions.csv").dropna()
X = df.iloc[:, [1]]  # Level
y = df.iloc[:, -1]   # Salary

model = LinearRegression().fit(X, y)
print("Level 11 Salary:", model.predict([[11]])[0])
print("Level 12 Salary:", model.predict([[12]])[0])
