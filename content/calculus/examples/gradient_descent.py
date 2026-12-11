# Gradient descent: walking downhill
# Almost every model in this course learns the same way: measure the slope of
# its error, then take a small step downhill, and repeat. Here it is with
# nothing but NumPy.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np


# The valley from slope_and_derivative.py. Its lowest point is at x = 3.
def f(x):
    return (x - 3) ** 2 + 1


# Its derivative, the slope at x.
def df(x):
    return 2 * (x - 3)


# %%
# One step by hand. Start at x = 0 with a learning rate of 0.1.
x = 0.0
learning_rate = 0.1
slope = df(x)
x = x - learning_rate * slope
print("slope at x=0:", slope, "-> new x:", round(x, 4))

# A second step from the new place.
slope = df(x)
x = x - learning_rate * slope
print("slope at x=0.6:", round(slope, 4), "-> new x:", round(x, 4))

# %%
# Repeat the same rule many times, for four different learning rates.
def descend(learning_rate, x=0.0, steps=8):
    path = [x]
    for _ in range(steps):
        x = x - learning_rate * df(x)
        path.append(x)
    return path


for lr in [0.1, 0.5, 0.9, 1.1]:
    path = descend(lr)
    print(f"lr={lr:<4} x: " + " ".join(f"{p:6.2f}" for p in path))

# %%
# Draw each run on the curve. The numbers show the order of the steps.
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, lr in zip(axes, [0.1, 0.5, 0.9, 1.1]):
    path = np.array(descend(lr))
    left, right = min(path.min(), 0) - 1, max(path.max(), 6) + 1
    xs = np.linspace(left, right, 300)
    ax.plot(xs, f(xs), color="lightgray", lw=2)
    ax.plot(path, f(path), "o-", color="tab:red", markersize=4, lw=1)
    for i in range(4):
        if i == 0 or path[i] != path[i - 1]:
            ax.annotate(str(i), (path[i], f(path[i])), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title(f"learning rate {lr}")
    ax.set_xlabel("x")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("learning_rates.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Two inputs: a long, narrow bowl f(x, y) = x^2 + 10y^2.
# The gradient collects the two slopes into a vector: (2x, 20y).
def bowl(p):
    x, y = p
    return x ** 2 + 10 * y ** 2


def gradient(p):
    x, y = p
    return np.array([2 * x, 20 * y])


p = np.array([4.0, 1.5])
print("height at (4, 1.5):", bowl(p))
print("gradient at (4, 1.5):", gradient(p))
step = p - 0.09 * gradient(p)
print("one step against the gradient:", step.round(4), "height", round(float(bowl(step)), 4))

# %%
# Thirty steps with learning rate 0.09.
trail = [p]
for _ in range(30):
    p = p - 0.09 * gradient(p)
    trail.append(p)
trail = np.array(trail)
for i in [0, 1, 2, 3, 10, 30]:
    print(f"step {i:2}: x = {trail[i][0]:7.4f}   y = {trail[i][1]:7.4f}   height {bowl(trail[i]):8.4f}")

# %%
# The path on a contour map (each ring is one height, like a hiking map).
xs, ys = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-2, 2, 200))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.contour(xs, ys, xs ** 2 + 10 * ys ** 2, levels=15, cmap="viridis", linewidths=0.8)
ax.plot(trail[:, 0], trail[:, 1], "o-", color="#d9480f", markersize=3, label="gradient descent, learning rate 0.09")
ax.plot(0, 0, "*", color="black", markersize=10, label="lowest point")
ax.set_aspect("equal")
ax.set_title("Gradient descent on f(x, y) = x² + 10y²")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("gd_path.png", dpi=120)  # script-only
# notebook-only: plt.show()

# %%
# Try: change the 2-D learning rate from 0.09 to 0.11 and run it again.
# Watch y. Can you explain what you see using the slope 20y?
