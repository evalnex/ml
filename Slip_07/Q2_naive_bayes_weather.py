import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

df = pd.read_csv("weather.csv").dropna()
le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

model = GaussianNB().fit(X, y)
print("Training Accuracy:", model.score(X, y))
print("Sample Prediction:", model.predict([X.iloc[0]])[0])
