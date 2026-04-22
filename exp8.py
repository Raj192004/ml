# Experiment 8: McCulloch Pitts Neuron Model (AND Gate)

import numpy as np

# Input Values
x1 = np.array([0, 0, 1, 1])
x2 = np.array([0, 1, 0, 1])

# Target Output (AND Gate)
y = np.array([0, 0, 0, 1])

# User Input
w1 = int(input("Enter weight w1 = "))
w2 = int(input("Enter weight w2 = "))
theta = int(input("Enter threshold = "))

# Weighted Sum
f = x1 * w1 + x2 * w2

# Activation Function
y_pred = (f >= theta).astype(int)

# Output Result
print("Predicted Output:", y_pred)

if np.all(y == y_pred):
    print("Correct weights and threshold")
    print("w1 =", w1)
    print("w2 =", w2)
    print("threshold =", theta)
else:
    print("Change the weights or threshold")

# Example:
# w1 = 1
# w2 = 1
# theta = 2