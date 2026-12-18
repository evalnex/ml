# Q1_two_layer_nn.py - Machine Learning Practical Solution
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# Build Neural Network model sequentially
model = Sequential([
    Dense(8, activation="relu", input_dim=2),
    Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# Train the model on training data
model.fit(X, y, epochs=100, verbose=0)

# Make predictions using the trained model
print("Predictions:", (model.predict(X) > 0.5).astype(int).flatten())
