# Q1_kmeans_mall.py - Machine Learning Practical Solution
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load the dataset from CSV file
df = pd.read_csv("mall_customers.csv").dropna()
X = df.iloc[:, [3, 4]]  # Annual Income & Spending Score

# Initialize K-Means clustering model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

# Create scatter plot
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df["Cluster"], cmap="rainbow")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Mall Customers K-Means")
# Display the plot
plt.show()
