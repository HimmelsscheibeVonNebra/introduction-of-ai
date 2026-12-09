# Derivatives and gradient descent
# Almost every model in this course is trained by one idea: compute the slope
# of the loss, then take a small step downhill. Here it is with nothing but
# NumPy.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return (x - 3) ** 2 + 1          # minimum at x = 3


def df(x):
    return 2 * (x - 3)               # derivative worked out by hand


def numerical_derivative(func, x, h=1e-4):
    """Central difference: the slope of a tiny secant line."""
    return (func(x + h) - func(x - h)) / (2 * h)


for x in [0.0, 3.0, 5.0]:
    print(f"x={x}: analytic {df(x):7.4f}   numerical {numerical_derivative(f, x):7.4f}")

# %%
# Gradient descent: x <- x - lr * f'(x)
def descend(lr, x=0.0, steps=8):
    path = [x]
    for _ in range(steps):
        x = x - lr * df(x)
        path.append(x)
    return path


for lr in [0.1, 0.5, 0.9, 1.1]:
    path = descend(lr)
    print(f"lr={lr:<4} x: " + " ".join(f"{p:6.2f}" for p in path))

# %%
# In two dimensions the derivative becomes the gradient: a vector of slopes.
def loss(p):
    x, y = p
    return x ** 2 + 5 * y ** 2       # an elongated bowl


def grad(p):
    x, y = p
    return np.array([2 * x, 10 * y])


p = np.array([4.0, 1.5])
trail = [p]
for _ in range(25):
    p = p - 0.08 * grad(p)
    trail.append(p)
trail = np.array(trail)
print("start", trail[0], "loss", loss(trail[0]))
print("end  ", trail[-1].round(4), "loss", round(float(loss(trail[-1])), 6))

# %%
xs, ys = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-2.5, 2.5, 200))
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.contour(xs, ys, xs ** 2 + 5 * ys ** 2, levels=15, cmap="viridis", linewidths=0.8)
ax.plot(trail[:, 0], trail[:, 1], "o-", color="#d9480f", markersize=3, label="gradient descent")
ax.set_aspect("equal")
ax.set_title("Gradient descent on f(x, y) = x² + 5y²")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("gd_path.png", dpi=120)
print("saved gd_path.png")
# notebook-only: plt.show()
