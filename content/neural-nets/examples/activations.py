# Activation functions: why a network needs a bend
# A layer only multiplies and adds, which is a straight-line operation. Two
# straight-line layers in a row are still one straight line. An activation
# function adds a bend, and many bends together can draw almost any shape.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
from math import erf

import matplotlib.pyplot as plt
import numpy as np


# The usual activation functions, written with NumPy
# step: 1 if the input is above 0, else 0 (the original perceptron)
def step(z):
    return (z > 0).astype(float)


# sigmoid: a smooth S-curve that squeezes any number into the range 0 to 1
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ReLU: keeps positive numbers, turns negative numbers into 0
def relu(z):
    return np.maximum(0, z)


# GELU: a smooth cousin of ReLU, used in Transformers (v * the chance that a bell curve is below v)
def gelu(z):
    return np.array([v * 0.5 * (1 + erf(v / np.sqrt(2))) for v in z])


# Try every function on the same five inputs and compare
z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("z       ", z)
print("step    ", step(z))
print("sigmoid ", sigmoid(z).round(3))
print("tanh    ", np.tanh(z).round(3))
print("ReLU    ", relu(z))
print("GELU    ", gelu(z).round(3))

# %%
# Without a bend, two layers collapse into one.
# Layer 1 multiplies by 3 and layer 2 by 2: together that is just "multiply by 6".
x = np.array([1.0, 2.0, 5.0])
print("two layers:", 2 * (3 * x), "  one layer:", 6 * x)

# With matrices it is the same story: W2 @ (W1 @ v) equals (W2 @ W1) @ v.
W1 = np.array([[1.0, 2.0],
               [0.0, 1.0]])
W2 = np.array([[2.0, 0.0],
               [1.0, 3.0]])
v = np.array([1.0, -1.0])
print("W2 @ (W1 @ v) =", W2 @ (W1 @ v), "   (W2 @ W1) @ v =", (W2 @ W1) @ v)

# Put a ReLU in between and the shortcut no longer works:
print("W2 @ relu(W1 @ v) =", W2 @ relu(W1 @ v))

# %%
# Many bends make a shape. A tiny network: 1 input -> 3 hidden ReLU units -> 1 output.
# Each hidden unit is a "hinge" that switches on at a different place.
w_hidden = np.array([1.0, 1.0, 1.0])
b_hidden = np.array([2.0, 0.0, -1.5])     # hinges at x = -2, 0 and 1.5
w_out = np.array([1.0, -2.0, 2.0])        # how much each hinge counts in the output

for x_value in [-3.0, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0]:
    hidden = relu(w_hidden * x_value + b_hidden)
    print(f"x = {x_value:4}   hidden = {hidden}   output = {hidden @ w_out:5.2f}")

# %%
# Draw the three hinges and their weighted sum for many x values at once.
xs = np.linspace(-3, 3, 301)
hidden_all = relu(np.outer(xs, w_hidden) + b_hidden)    # 301 rows, one column per unit
output_all = hidden_all @ w_out

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for j in range(3):
    axes[0].plot(xs, w_out[j] * hidden_all[:, j], lw=2, label=f"unit {j + 1} × {w_out[j]:+.0f}")
axes[0].set_title("Three ReLU hinges (times their output weight)")
axes[0].legend()
axes[1].plot(xs, output_all, color="black", lw=2.5)
axes[1].set_title("Their sum: the network's output")
for ax in axes:
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("input x")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("relu_pieces.png", dpi=100)  # script-only

# %%
# Try: move a hinge by changing one number in b_hidden, or add a fourth unit.
# Try: replace relu with step in the drawing. What happens to the shape?
