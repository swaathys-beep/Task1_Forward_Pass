
import numpy as np

# 1. Initialise random seed
np.random.seed(1)

# 2. Create weights and biases
W1 = np.random.randn(3, 4)
b1 = np.zeros(4)

W2 = np.random.randn(4, 1)
b2 = np.zeros(1)

# 3. Define ReLU activation function
def relu(x):
    return np.maximum(0, x)

# 4. Define Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 5. Define forward pass
def forward(x):
    # Input layer to hidden layer
    z1 = np.dot(x, W1) + b1
    hidden = relu(z1)

    # Hidden layer to output layer
    z2 = np.dot(hidden, W2) + b2
    output = sigmoid(z2)

    return hidden, output

# 6. Input data
x = np.array([0.5, -1.2, 3.0])

# 7. Run forward pass
hidden, output = forward(x)

# 8. Print results
print("Input:", x)
print("Hidden layer values:", hidden)
print("Output probability:", output)

# 9. Print shapes
print("\nWeight and Bias Shapes:")
print("W1:", W1.shape)
print("b1:", b1.shape)
print("W2:", W2.shape)
print("b2:", b2.shape)
print("Input shape:", x.shape)
print("Hidden shape:", hidden.shape)
print("Output shape:", output.shape)
