# Q2_multiple_lr_house.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset from CSV file
df = pd.read_csv("house_price.csv").dropna()
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize Linear Regression model
model = LinearRegression().fit(X_train, y_train)

print("R2 Score:", model.score(X_test, y_test))
# Make predictions using the trained model
print("Sample Predictions:", model.predict(X_test)[:5])
