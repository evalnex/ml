# Q2_kmeans_employees.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load the dataset from CSV file
df = pd.read_csv("employees.csv").dropna()
X = df.select_dtypes(include="number")

# Elbow method & Silhouette Score
for k in range(2, 6):
    # Initialize K-Means clustering model
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    # Calculate Silhouette Score for clustering
    print(f"k={k} | Inertia={km.inertia_:.2f} | Silhouette={silhouette_score(X, km.labels_):.3f}")

# Initialize K-Means clustering model
df["Cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)
print(df.head())
