# Experiment 9: Single Layer Perceptron

def activate(x):
    return 1 if x >= 0 else 0


def train_perceptron(inputs, outputs, learning_rate=0.1, epochs=100):
    w1, w2, b = 0.0, 0.0, 0.0

    for epoch in range(epochs):
        total_error = 0

        for i in range(len(inputs)):
            x1, x2 = inputs[i]
            target = outputs[i]

            net = w1 * x1 + w2 * x2 + b
            predicted = activate(net)

            error = target - predicted

            w1 = w1 + learning_rate * error * x1
            w2 = w2 + learning_rate * error * x2
            b = b + learning_rate * error

            total_error += abs(error)

        if total_error == 0:
            break

    return w1, w2, b


def test_gate(name, inputs, outputs):
    print("\n", name, "Gate")

    w1, w2, b = train_perceptron(inputs, outputs)

    for x1, x2 in inputs:
        y = activate(w1 * x1 + w2 * x2 + b)
        print("Input:", (x1, x2), "Output:", y)

    print("Weights:")
    print("w1 =", w1)
    print("w2 =", w2)
    print("bias =", b)


# Inputs
inputs = [(0,0), (0,1), (1,0), (1,1)]

# Test Gates
test_gate("AND", inputs, [0,0,0,1])
test_gate("OR", inputs, [0,1,1,1])
test_gate("NAND", inputs, [1,1,1,0])
test_gate("NOR", inputs, [1,0,0,0])