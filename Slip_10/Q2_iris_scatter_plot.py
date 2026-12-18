# Q2_iris_scatter_plot.py - Machine Learning Practical Solution
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load iris.csv if available, else fallback to sklearn iris
try:
    # Load the dataset from CSV file
    df = pd.read_csv("iris.csv")
except FileNotFoundError:
    iris = load_iris(as_frame=True)
    df = iris.frame

# Convert categorical species/target column to numeric
cat_cols = df.select_dtypes(include=["object", "category"]).columns
for col in cat_cols:
    df[col] = df[col].astype("category").cat.codes

print(df.head())
# Create scatter plot
plt.scatter(df.iloc[:, 0], df.iloc[:, 1], c=df.iloc[:, -1], cmap="viridis")
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])
plt.title("Iris Scatter Plot")
# Display the plot
plt.show()
