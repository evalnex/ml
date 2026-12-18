# Q2_agglomerative_wholesale.py - Machine Learning Practical Solution
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

# Load the dataset from CSV file
df = pd.read_csv("wholesale.csv").dropna()
X = df.select_dtypes(include="number")

# Initialize Agglomerative Hierarchical Clustering
hc = AgglomerativeClustering(n_clusters=3, linkage="ward")
df["Cluster"] = hc.fit_predict(X)
print(df[["Region", "Cluster"]].head(10) if "Region" in df.columns else df.head(10))
