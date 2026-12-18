# Q2_simple_lr_boston.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load the dataset from CSV file
df = pd.read_csv("boston_houses.csv").dropna()
X = df[["RM"]]
y = df["Price"]

# Initialize Linear Regression model
model = LinearRegression().fit(X, y)
print("R2 Score:", model.score(X, y))
# Make predictions using the trained model
print("Predicted Price for 6 rooms:", model.predict([[6]])[0])
