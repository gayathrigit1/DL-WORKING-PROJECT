import numpy as np

# XOR Gate Truth Table
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Initialize weights
np.random.seed(42)

# Network: 2 Input -> 4 Hidden -> 1 Output
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 10000


# Sigmoid Activation Function
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


# Training
for epoch in range(epochs):

    # Forward Propagation
    hidden = sigmoid(np.dot(X, W1) + b1)

    output = sigmoid(np.dot(hidden, W2) + b2)

    # Calculate Loss
    loss = -np.mean(
        y * np.log(output + 1e-8)
        + (1 - y) * np.log(1 - output + 1e-8)
    )

    # Backpropagation
    output_error = output - y

    dW2 = np.dot(hidden.T, output_error) / len(X)
    db2 = np.mean(output_error, axis=0, keepdims=True)

    hidden_error = (
        np.dot(output_error, W2.T)
        * hidden
        * (1 - hidden)
    )

    dW1 = np.dot(X.T, hidden_error) / len(X)
    db1 = np.mean(hidden_error, axis=0, keepdims=True)

    # Update Weights
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if (epoch + 1) % 2000 == 0:
        print("Epoch:", epoch + 1, "Loss:", round(float(loss), 6))


# Final Testing
hidden = sigmoid(np.dot(X, W1) + b1)
output = sigmoid(np.dot(hidden, W2) + b2)

predictions = (output >= 0.5).astype(int)

print("\nXOR Gate Results")
print("Input\tTarget\tPrediction")

for inputs, target, prediction in zip(X, y, predictions):

    print(inputs, "\t", target[0], "\t", prediction[0])

print("\nFinal Loss:", float(loss))