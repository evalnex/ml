# Q1_ridge_lasso_boston.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso

# Load the dataset from CSV file
df = pd.read_csv("boston_houses.csv").dropna()
X = df[["RM"]]
y = df["Price"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize Ridge Regression (L2 regularization)
ridge = Ridge(alpha=1.0).fit(X_train, y_train)
# Initialize Lasso Regression (L1 regularization)
lasso = Lasso(alpha=0.1).fit(X_train, y_train)

# Make predictions using the trained model
print("Ridge R2:", ridge.score(X_test, y_test), "| 5 Rooms Price:", ridge.predict([[5]])[0])
# Make predictions using the trained model
print("Lasso R2:", lasso.score(X_test, y_test), "| 5 Rooms Price:", lasso.predict([[5]])[0])
