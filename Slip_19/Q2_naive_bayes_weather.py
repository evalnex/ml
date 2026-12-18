# Q2_naive_bayes_weather.py - Machine Learning Practical Solution
import pandas as pd
# Encode categorical labels into numeric values
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

# Load the dataset from CSV file
df = pd.read_csv("weather.csv").dropna()
# Encode categorical labels into numeric values
le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Initialize Gaussian Naive Bayes classifier
model = GaussianNB().fit(X, y)
print("Training Accuracy:", model.score(X, y))
# Make predictions using the trained model
print("Sample Prediction:", model.predict([X.iloc[0]])[0])
