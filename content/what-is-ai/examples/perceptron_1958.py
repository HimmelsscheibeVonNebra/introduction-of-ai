# The perceptron and the first AI winter
# Frank Rosenblatt's perceptron (1958) learned simple logic functions from
# examples. Minsky and Papert (1969) showed that a single perceptron can
# never learn XOR. Watch both results happen.

# %%
import numpy as np

INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
TARGETS = {
    "AND": np.array([0, 0, 0, 1]),
    "OR":  np.array([0, 1, 1, 1]),
    "XOR": np.array([0, 1, 1, 0]),
}


def train_perceptron(x, y, epochs=20, lr=0.1):
    """Rosenblatt's learning rule: nudge the weights toward each mistake."""
    w = np.zeros(2)
    b = 0.0
    for epoch in range(1, epochs + 1):
        mistakes = 0
        for xi, target in zip(x, y):
            output = 1 if xi @ w + b > 0 else 0
            error = target - output          # -1, 0 or +1
            if error != 0:
                w += lr * error * xi
                b += lr * error
                mistakes += 1
        if mistakes == 0:
            return w, b, epoch               # converged
    return w, b, None                        # never converged


# %%
for name, y in TARGETS.items():
    w, b, epoch = train_perceptron(INPUTS, y)
    predictions = [(1 if xi @ w + b > 0 else 0) for xi in INPUTS]
    status = f"learned in {epoch} epochs" if epoch else "FAILED after 20 epochs"
    print(f"{name:3}  target={y.tolist()}  predicted={predictions}  {status}")

# %%
# Why XOR fails: a perceptron draws ONE straight line through the input
# plane. AND and OR can be separated by a line; XOR's 1s sit on opposite
# corners, so no single line works. Chapter 19 shows how adding a hidden
# layer solves it -- the idea that ended the winter decades later.
