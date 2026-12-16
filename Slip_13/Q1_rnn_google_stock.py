import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

df = pd.read_csv("google_stock.csv").dropna()
prices = df[["Close"]].values

scaler = MinMaxScaler()
scaled = scaler.fit_transform(prices)

X, y = [], []
for i in range(10, len(scaled)):
    X.append(scaled[i-10:i, 0])
    y.append(scaled[i, 0])
X, y = np.array(X), np.array(y)
X = X.reshape((X.shape[0], X.shape[1], 1))

model = Sequential([SimpleRNN(32, input_shape=(10, 1)), Dense(1)])
model.compile(optimizer="adam", loss="mse")
model.fit(X, y, epochs=5, batch_size=16, verbose=0)

pred = scaler.inverse_transform(model.predict(X[-1:]))[0][0]
last = prices[-1][0]
print(f"Last: {last:.2f}, Next Day Pred: {pred:.2f} -> Trend: {'Increasing' if pred > last else 'Decreasing'}")
