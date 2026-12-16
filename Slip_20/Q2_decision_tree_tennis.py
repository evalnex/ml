import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("tennis.csv").dropna()
for col in df.columns:
    df[col] = LabelEncoder().fit_transform(df[col])

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

dt = DecisionTreeClassifier(criterion="entropy").fit(X, y)
print("Accuracy:", dt.score(X, y))
print("Prediction:", dt.predict([X.iloc[0]])[0])
