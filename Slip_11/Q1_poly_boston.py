# Q1_poly_boston.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Load the dataset from CSV file
df = pd.read_csv("boston_houses.csv").dropna()
X = df[["RM"]]
y = df["Price"]

# Generate polynomial features
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Initialize Linear Regression model
model = LinearRegression().fit(X_poly, y)
print("R2 Score:", model.score(X_poly, y))
# Make predictions using the trained model
print("Predicted Price for 6 rooms:", model.predict(poly.transform([[6]]))[0])
