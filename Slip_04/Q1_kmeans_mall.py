import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("mall_customers.csv").dropna()
X = df.iloc[:, [3, 4]]  # Annual Income & Spending Score

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df["Cluster"], cmap="rainbow")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Mall Customers K-Means")
plt.show()
