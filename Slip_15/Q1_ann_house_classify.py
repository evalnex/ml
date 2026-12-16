import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

df = pd.read_csv("house_price.csv").dropna()
X = df.iloc[:, :-1]
y = (df.iloc[:, -1] > df.iloc[:, -1].mean()).astype(int)  # 1: Above avg, 0: Below avg

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = Sequential([
    Dense(16, activation="relu", input_dim=X_train.shape[1]),
    Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=10, verbose=0)
print("Test Accuracy:", model.evaluate(X_test, y_test, verbose=0)[1])
