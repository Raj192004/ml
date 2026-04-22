# -------------------- NumPy --------------------
import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6]])
y = np.array([0, 1, 1])

print("NumPy Mean:", np.mean(X, axis=0))

weights = np.array([0.5, 0.8])
prediction = np.dot(X, weights)
print("Dot Product:", prediction)


# # -------------------- Pandas --------------------
import pandas as pd

data = pd.DataFrame({
    'Age': [22, 25, 30, 28],
    'Salary': [20000, 25000, 30000, 28000],
    'Purchased': [0, 1, 1, 0]
})

X = data[['Age', 'Salary']]
y = data['Purchased']

print("\nPandas DataFrame:")
print(X)
print(y)


# -------------------- Matplotlib --------------------
import matplotlib.pyplot as plt

epochs = [1, 2, 3, 4, 5]
loss = [0.8, 0.6, 0.4, 0.3, 0.2]

plt.plot(epochs, loss)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()


# # -------------------- Scikit-learn --------------------
from sklearn.linear_model import LinearRegression

X = [[1], [2], [3], [4]]
y = [2, 4, 6, 8]

model = LinearRegression()
model.fit(X, y)

print("\nPrediction for 5:", model.predict([[5]]))


# # -------------------- TensorFlow / Keras --------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

X = np.array([[22, 20000], [25, 25000], [30, 30000], [28, 28000]])
y = np.array([0, 1, 1, 0])

model = Sequential([
    Dense(10, activation='relu', input_shape=(2,)),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=10)

print("\nModel Training Completed")