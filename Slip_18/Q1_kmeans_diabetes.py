import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("diabetes.csv").dropna()
X = StandardScaler().fit_transform(df.iloc[:, :-1])

km = KMeans(n_clusters=2, random_state=42, n_init=10)
df["Cluster"] = km.fit_predict(X)
print(df[["Cluster"]].value_counts())
