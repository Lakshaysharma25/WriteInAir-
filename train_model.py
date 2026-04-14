import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import urllib.request
import os

print("Downloading MNIST digits dataset...")
urllib.request.urlretrieve(
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "mnist.npz"
)

print("Loading data...")
with np.load("mnist.npz") as f:
    x_train, y_train = f["x_train"], f["y_train"]
    x_test,  y_test  = f["x_test"],  f["y_test"]

# Flatten 28x28 to 784
x_train = x_train.reshape(len(x_train), -1).astype("float32") / 255.0
x_test  = x_test.reshape(len(x_test),   -1).astype("float32") / 255.0

# Use subset for faster training
print("Training on 30000 samples...")
x_train = x_train[:30000]
y_train = y_train[:30000]

print("Training model... (2-3 minutes)")
model = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    max_iter=20,
    verbose=True,
    random_state=42
)
model.fit(x_train, y_train)

acc = model.score(x_test, y_test)
print(f"\nAccuracy: {acc*100:.2f}%")

# Save model
with open("digit_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as digit_model.pkl ✅")