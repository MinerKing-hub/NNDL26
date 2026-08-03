import numpy as np
import matplotlib.pyplot as plt

# AND Gate Data
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([0, 0, 0, 1])

# Initialize weights and bias
w1 = np.random.rand()
w2 = np.random.rand()
b = np.random.rand()

lr = 0.1
epochs = 20


# Step Activation Function
def step(x):
    if x >= 0:
        return 1
    else:
        return 0


# Training the Perceptron
for epoch in range(epochs):

    for i in range(len(X)):

        x1 = X[i][0]
        x2 = X[i][1]

        net = w1 * x1 + w2 * x2 + b

        output = step(net)

        error = Y[i] - output

        w1 = w1 + lr * error * x1
        w2 = w2 + lr * error * x2
        b = b + lr * error


print("Final Weights")
print("w1 =", round(w1, 3))
print("w2 =", round(w2, 3))
print("b  =", round(b, 3))

print("\nPredicted Output")

for i in range(len(X)):

    x1 = X[i][0]
    x2 = X[i][1]

    net = w1 * x1 + w2 * x2 + b
    output = step(net)

    print(X[i], "->", output)


# ---------------- Plot ----------------

plt.figure(figsize=(6, 6))

for i in range(len(X)):
    if Y[i] == 0:
        plt.scatter(
            X[i][0],
            X[i][1],
            color="red",
            s=100,
            label="Output = 0" if i == 0 else ""
        )
    else:
        plt.scatter(
            X[i][0],
            X[i][1],
            color="blue",
            s=100,
            label="Output = 1"
        )

x_line = np.linspace(-0.5, 1.5, 100)

if w2 != 0:
    y_line = -(w1 * x_line + b) / w2
    plt.plot(x_line, y_line,
             color="green",
             linewidth=2,
             label="Decision Boundary")

plt.xlim(-0.5, 1.5)
plt.ylim(-0.5, 1.5)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Perceptron AND Gate")
plt.grid(True)
plt.legend()

plt.show()