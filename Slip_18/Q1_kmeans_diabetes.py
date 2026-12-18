# Q1_kmeans_diabetes.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.cluster import KMeans
# Standardize features (mean=0, variance=1)
from sklearn.preprocessing import StandardScaler

# Load the dataset from CSV file
df = pd.read_csv("diabetes.csv").dropna()
# Standardize features (mean=0, variance=1)
X = StandardScaler().fit_transform(df.iloc[:, :-1])

# Initialize K-Means clustering model
km = KMeans(n_clusters=2, random_state=42, n_init=10)
df["Cluster"] = km.fit_predict(X)
print(df[["Cluster"]].value_counts())
