# Q1_rnn_google_stock.py - Machine Learning Practical Solution
import numpy as np
import pandas as pd
# Scale features to [0, 1] range
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Load the dataset from CSV file
df = pd.read_csv("google_stock.csv").dropna()
prices = df[["Close"]].values

# Scale features to [0, 1] range
scaler = MinMaxScaler()
scaled = scaler.fit_transform(prices)

X, y = [], []
for i in range(10, len(scaled)):
    X.append(scaled[i-10:i, 0])
    y.append(scaled[i, 0])
X, y = np.array(X), np.array(y)
X = X.reshape((X.shape[0], X.shape[1], 1))

# Build Neural Network model sequentially
model = Sequential([SimpleRNN(32, input_shape=(10, 1)), Dense(1)])
model.compile(optimizer="adam", loss="mse")
# Train the model on training data
model.fit(X, y, epochs=5, batch_size=16, verbose=0)

# Make predictions using the trained model
pred = scaler.inverse_transform(model.predict(X[-1:]))[0][0]
last = prices[-1][0]
print(f"Last: {last:.2f}, Next Day Pred: {pred:.2f} -> Trend: {'Increasing' if pred > last else 'Decreasing'}")
