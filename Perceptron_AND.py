import numpy as np

# AND Gate Truth Table
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])

# Initialize weights and bias
weights = np.zeros(2)
bias = 0
learning_rate = 0.1
epochs = 20


# Step Activation Function
def step(value):
    return 1 if value >= 0 else 0


# Training the Perceptron
for epoch in range(epochs):

    errors = 0

    for inputs, target in zip(X, y):

        net = np.dot(inputs, weights) + bias
        prediction = step(net)

        error = target - prediction

        weights += learning_rate * error * inputs
        bias += learning_rate * error

        if error != 0:
            errors += 1

    if errors == 0:
        print("Training converged")
        break


# Testing
print("\nAND Gate Results")
print("Input\tTarget\tPrediction")

for inputs, target in zip(X, y):

    net = np.dot(inputs, weights) + bias
    prediction = step(net)

    print(inputs, "\t", target, "\t", prediction)

print("\nFinal Weights:", weights)
print("Final Bias:", bias)